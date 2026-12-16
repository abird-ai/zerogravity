# Models

[Text generation](#text-generation) · [Previews](#previews-and-diagnostics) ·
[Model roadmap](#model-roadmap) · [Audio](#audio) · [Image generation](#image-generation)

**●** `run` + `serve` · **◑** `serve` only · **○** Smoke test only ·
**—** No confirmed public route

**★ Mature (highly optimized)** · Stars link to repeated end-to-end gains
for that model, format and backend across workloads, not just a faster
[kernel](KERNELS.md). GPU results are on Linux.

## Text generation

### Original BF16 · Safetensors

| Model | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| [Qwen3.5 0.8B][q08] | ● | ● | — | — |
| [Qwen3.5 2B][q2] | ● [★][native2b] | ● | — | — |
| [Qwen3.8 27B][q27] | ● | — | — | — |

[Qwen3.5 2B on ROCm][native2b] (`--numerical native`) beat vLLM on raw
throughput at 2K and 8K inputs but trailed at 1K. This held for one and
eight concurrent requests with 128- and 256-token output caps, without
prefix reuse. It does not extend to every latency measure or to 0.8B.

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
  After [recurrence][cpu-gdn] and [attention][cpu-pv] improvements,
  [CPU decode tuning][cpu-mv] cut median one-token forward time by
  18–26% on Q4_K_M and 21–23% on Q8_0 in a short four-thread test.
  That short test used the earlier ReferenceV1 arithmetic.
  [Grouped attention][cpu-grouped] cut ReferenceV1 prefill time by
  23–44% at 1K and 2K with identical final Rust logits and state.
  **[The CPU default matched batched llama.cpp bit for bit][cpu-medium]**
  on both files at both lengths: 432 greedy decisions including stops,
  and all 107,274,240 logits. This was a direct comparison with llama.cpp
  1.1.1 Haswell, F32 KV, no flash attention or weight repacking.
  It checked correctness, not throughput parity.
  On a separate 131-token prompt, [batching][cpu-batch] cut prefill
  time by 37% for Q4_K_M and 25% for Q8_0 versus serial CPU execution.
  [Four-token tiles][cpu-mm] cut time by 9–16% and 27–31% respectively
  versus batched dots in a second comparison. Both preserved final
  logits and state bit for bit.
- **GPU:** use [`serve` with a 512-token context][serve], including output.
  [ROCm on gfx1151][packed] processes Q4_K_M and Q8_0 prompts in groups
  of 16 or eight tokens when memory permits. Smaller tails and decode
  run one token at a time.
  Wider GPU contexts are diagnostic only. Even after [prefill
  improvements][hashes], 2K requests were substantially slower than
  [llama.cpp HIP][packed] on the same files; continuations differed.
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

These tests cover specific files or tasks, not public `run` or `serve`
routes. Qwen4 used a private CPU integration. Its Q4 sparse and state
checks do not cover Q8. Low-bit GGUF trials used local requantizations,
not published checkpoints.

| Model · task | Tested on | Scope |
|---|---|---|
| Qwen3.5 0.8B · [split GGUF][split] | CPU | All 320 tensors matched the original Q8_0 after a local split. File reads only, no split `run` or `serve`. |
| Qwen4 · [per-layer embedding][ple] | CPU | Integer addresses and [scaled Q4_0 and FP8 lookups][ple-scale]. [Bounded gathers][gathers-q4] on synthetic splits; IQ4_NL lookup in [Q4 execution][sparse-q4]. |
| Qwen4 · [sparse indexer][qsa] | CPU | Grouped keys and causal masks on synthetic and [Q4 decode][sparse-q4] inputs. Exact ties can differ from PyTorch. |
| Qwen4 · [text traversal][walk] | CPU | Three synthetic blocks: GDN, sparse attention, [residual streams and experts][streams]. All 272 logits within 1e-5 of the independent control. [Vector prefill][prompt-q4] matched serial final logits. [Logical GGML prefill][logical-q4] matched across physical tiles. Genuine Q4 results below. |
| Qwen4 · [split dense projections][dense-q4] | CPU | Synthetic FP8 trunk and readout, scaled Q8_0 indexer and PLE: 272/272 logit words unchanged. [Dense and routed F32 controls][dots-q4] matched Haswell separately. NVFP4 dot tested separately. |
| Qwen4 · [routed expert scales][routed-q4] | CPU | Three GGML layouts matched by expert ID. Synthetic FP8 and Q8_0 experts preserved all 272 logit words. |
| Qwen4 · [state admission][state-q4] | CPU | Synthetic split model: reserved 8,192 or 16,387 positions, ran 17 tokens. Tested refusal, retry and release. |
| Qwen4 · [native text protocol][native-q4] | CPU | Verified vocabulary, raw text and the published single-user high-effort prompt. [Pinned text supplier](../.agents/plans/model-acquisition/README.md#explicit-components) for split weights. No general chat or tools. |
| Qwen4 · [greedy generation][generate-q4] | CPU | [Separate text and split weight snapshots][pair-q4] (synthetic): [resumable prefill][resume-q4], [worker handoff][worker-q4], [UTF-8 streaming][utf8-q4], both stops, cancellation and retry. [Framed Q4 release](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-release-stream): 542 prompt IDs, four selections and 17 output bytes matched. |
| Qwen4 · [private scheduler](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-scheduler-composition) | CPU | [Private SDK tasks](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-task-lifecycle) verified with paired snapshots, cancellation, retry and shutdown. Raw and framed output matched direct generation at length caps. The [native framed answer](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop) matched Haswell in independent replay: 102 greedy decisions through stop, all 25,328,640 FP32 logits and 454 bytes. Both stop IDs and backpressure checked on the split fixture. [Opt-in retained readout](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission) passed at 3 GiB, including pressure refusal, retry and [512 + 30 prompt IDs](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill). No public route. |
| Qwen4-35B-A3B · [UD-Q4_K_XL](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-text-composition) | CPU | 5- and 19-ID prompts: exact rollback/retry, six greedy IDs and all 1,489,920 FP32 logits matched llama.cpp Haswell. Checked recurrent state and KV appends on the 19-ID case. [Sparse decode][sparse-q4]: all logits and masks matched through 2,066. Fresh 2,083-ID prefill: all eight readouts matched through 2,090, including with [cross-tile expert grouping](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch). No product grant. |
| Qwen4-35B-A3B · [UD-Q8_K_XL](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition) | CPU | Streamed 27-ID native frame: all 119 decisions through stop, 29,550,080 finite FP32 logits and 534 bytes matched llama.cpp Haswell. [Private SDK](../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk) passed retry, cancellation and shutdown at 3 GiB. No public route. |
| Qwen3.5 0.8B · [low-bit GGUF][low] | CPU, ROCm | Q1_0, Q2_0, mixed Q2_K/Q3_K, IQ4_NL and IQ4_XS. Execution only, not a quality check. |
| Qwen3.5 0.8B · [ternary GGUF][ternary] | CPU, ROCm | TQ1_0 and TQ2_0 projections with a tied Q6_K embedding and output. Execution only. |
| Qwen3.5 0.8B · [Q5 GGUF][q5] | CPU, ROCm | Q5_0 and Q5_1 projections, tied Q6_K embedding and output. Execution only. |
| Qwen3.5 0.8B · [IQ grids and MXFP4][grids] | CPU, ROCm | One FFN up projection per new format in a Q8_0 file. Execution only. |
| Qwen3.5 0.8B · [GGUF output scales][scaled] | CPU | Layer 0 FFN projections only: NVFP4, F8_E4M3 and Q8_0. No scaled model route. |
| Qwen3.5 0.8B · [mixed GGUF][cpu] | CPU | Q5, IQ and MXFP4 projections in one file. |
| Qwen3.5 0.8B Base · [Surogate FP8][fp8] | CPU | Dynamic W8A8 diagnostic. Ordered PyTorch logits and sampled state matched through 1,156 consumed IDs. Separate short `bmm`: 37/39 top-1. State size checked, physical state admission still open. |
| Gemma 4 E2B-it · [plain text][gemma] | CPU, ROCm | Bounded generation tests with the original weights. No public chat route. |
| Gemma 4 E2B-it · [speech][api] | CPU | Transcription and translation of synthesized speech via test adapters only. |
| BERT · [embeddings][api] | CPU | Synthetic fixture only. Trained MiniLM-L6-v2 remains unverified. |

## Model roadmap

Candidates only, not supported checkpoints. The tables group models by task,
not delivery order.

### Next

1. [Qwen4-35B-A3B][q4] — broader text qualification and product eligibility;
   GPU execution remains unverified.
2. [Qwen3.8-Flash-Next][flash] — deferred, with its own source and
   architecture checks.

### Text, vision and retrieval

| Family | Checkpoints | Task |
|---|---|---|
| DeepSeek | [R1-Distill-Qwen-1.5B][r1] · [V4.1-Flash][v4] | Text reasoning; image input on V4.1 |
| GLM | [4.7-Flash][glm47] · [5.3-Flash][glm53] | Text generation; image input on 5.3 |
| Inkling | [Inkling 2 Mini][mini] · [Inkling 2 Small][small] | Text and images → text |
| Inkling | [Original Inkling][inkling] | Text, images and audio → text |
| Gemma 4 | [26B-A4B-it][g26] · [31B-it][g31] | Mixture-of-experts and dense text generation |
| Llama & Mistral | [Llama 3.2 1B Instruct][llama] · [Ministral 3 3B Instruct][ministral] | Small instruction models |
| Retrieval | [MiniLM-L6-v2][minilm] · [Qwen3 Embedding 0.6B][embed] · [Qwen3 Reranker 0.6B][rank] | Embed text and rerank search results |

### Audio

| Task | Checkpoints |
|---|---|
| Transcription | [Whisper Tiny][whisper] · [Parakeet TDT 0.6B v3][parakeet] · [Qwen3 ASR 0.6B][asr] |
| Speech translation | [Whisper Tiny][whisper] · [Canary 1B v2][canary] |
| Speech synthesis | [Kokoro 82M][kokoro] · [Qwen3 TTS 12Hz 0.6B CustomVoice][tts] |

### Image generation

| Diffusion / flow model | Size | Task |
|---|---:|---|
| [DDPM CIFAR-10][ddpm] | 36M | Generate 32×32 images without a text prompt |
| [SANA-Sprint][sana] | 0.6B | Text to image in 1–4 steps |
| [Segmind SSD-1B][ssd1] | 1.3B | Text to image with a distilled SDXL model |
| [Lumina-Image 2.0][lumina] | 2B | Text to image with a flow transformer |
| [FLUX.2 klein][klein] | 4B | Text to image and multi-reference editing |

Sizes refer to the image model, not the whole pipeline or its memory use.
All five model cards list Apache 2.0. Other components can have separate
terms, including the Gemma text encoder in SANA-Sprint.

[Model priorities][priorities] · [Qwen4 plan][next] · [Qwen4 GGUFs][q4gg] ·
[Audio and image plan][media]

Update the relevant row when a model, file, task or backend changes. Link
an end-to-end result before promoting a candidate or adding a star.

[hashes]: ../.agents/plans/model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md
[packed]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md
[q08]: https://huggingface.co/Qwen/Qwen3.5-0.8B
[q2]: https://huggingface.co/Qwen/Qwen3.5-2B
[q27]: https://huggingface.co/Qwen/Qwen3.8-27B
[sources]: ../crates/zerogravity/src/qwen35_source/source_inventory.rs
[rocm]: ../.agents/plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#actual-baseline-results
[native2b]: ../.agents/plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#read-the-crossed-axes
[cuda]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#qwen35-2b-matched-c8-after-the-cohort-fixes
[loader]: ../crates/zerogravity/src/loading/qwen_source.rs
[ssd]: ../.agents/plans/model-execution/evidence/PERFORMANCE_HISTORY.md#zerogravity-27b-streamed-from-ssd
[affine]: ../.agents/plans/model-execution/evidence/ROCM_AFFINE_K_2026-12-14.md
[resident]: ../.agents/plans/model-execution/evidence/ROCM_RESIDENT_GGUF_2026-12-14.md
[mixed]: ../.agents/plans/model-execution/evidence/CPU_PACKED_QWEN_AND_FP8_2026-12-13.md#available-originals-and-scope
[cpu-batch]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-prompt-batches
[cpu-mm]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#native-cpu-matrix-prefill
[cpu-mv]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-matrix-vector-decode
[cpu-grouped]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-grouped-attention
[cpu-medium]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#ggml-cpu-default
[cpu-pv]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-attention-values
[cpu-gdn]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-source-gdn
[files]: https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
[serve]: OPENAI.md#start-a-local-server
[vulkan]: ../.agents/plans/platform-and-release/TODO.md#dynamic-musl-vulkan-distributions
[batch]: ../.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md#p12-b3--batch-native-resident-forwardplan
[inputs]: ../.agents/plans/model-execution/evidence/CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md#inputs
[low]: ../.agents/plans/model-execution/TODO.md#quantized-execution--13-dec
[split]: ../.agents/plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md
[prompt-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-prompt-batches
[dots-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#ggml-projection-corrections
[logical-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#logical-ggml-prefill
[routed-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales
[dense-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections
[gathers-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-prompt-gathers
[ple-scale]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup
[ple]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#source-and-lookup-controls
[qsa]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#causal-indexer
[streams]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#residual-streams-and-experts
[walk]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#transactional-text-traversal
[native-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-token-protocol
[state-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#retained-state-admission
[pair-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#paired-cache-snapshots
[utf8-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-text-streaming
[generate-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#bounded-cpu-generation
[worker-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#generation-across-worker-yields
[resume-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#resumable-prompt-ingestion
[sparse-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#multi-batch-sparse-continuation
[scaled]: ../.agents/plans/model-execution/evidence/CPU_GGML_EXTERNAL_SCALES_2026-12-14.md
[grids]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_GRIDS_2026-12-14.md
[q5]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_Q5_2026-12-14.md
[ternary]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_TERNARY_2026-12-14.md
[cpu]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md
[fp8]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md
[gemma]: ../.agents/plans/model-execution/TODO.md#225fc5e1a520--shared-family-sources-and-finite-learned-model-diagnostics
[api]: OPENAI.md#supported-surface
[next]: ../.agents/plans/cpu-gpu-optimization/TODO.md#quantized-rocm-and-qwen4-35b-a3b
[q4]: https://huggingface.co/Qwen/Qwen4-35B-A3B
[q4gg]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
[flash]: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
[r1]: https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
[v4]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
[glm47]: https://huggingface.co/zai-org/GLM-4.7-Flash
[glm53]: https://huggingface.co/zai-org/GLM-5.3-Flash
[mini]: https://huggingface.co/thinkingmachines/Inkling-2-Mini
[small]: https://huggingface.co/thinkingmachines/Inkling-2-Small
[inkling]: https://huggingface.co/thinkingmachines/Inkling
[g26]: https://huggingface.co/google/gemma-4-26B-A4B-it
[g31]: https://huggingface.co/google/gemma-4-31B-it
[llama]: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
[ministral]: https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512
[minilm]: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
[embed]: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
[rank]: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
[whisper]: https://huggingface.co/openai/whisper-tiny
[parakeet]: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
[asr]: https://huggingface.co/Qwen/Qwen3-ASR-0.6B
[canary]: https://huggingface.co/nvidia/canary-1b-v2
[kokoro]: https://huggingface.co/hexgrad/Kokoro-82M
[tts]: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
[ddpm]: https://huggingface.co/google/ddpm-cifar10-32
[sana]: https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px
[ssd1]: https://huggingface.co/segmind/SSD-1B
[lumina]: https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0
[klein]: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
[priorities]: ../.agents/plans/FULL_IMPLEMENTATION_PLAN.md#model-and-source-priorities
[media]: ../.agents/plans/multimodal/TODO.md
