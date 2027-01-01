# Models

[Text generation](#text-generation) · [Previews](#previews-and-diagnostics) ·
[Qwen4](#qwen4-35b-a3b) · [Dynamic FP8](#dynamic-fp8) ·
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
| [Qwen3.5 0.8B][q08] | ● | ● | — | ● |
| [Qwen3.5 2B][q2] | ● [★][native2b] | ● | — | ● |
| [Qwen3.8 27B][q27] | ● | — | — | ● |

[Qwen3.5 2B on ROCm][native2b] (`--numerical native`, no prefix reuse)
led vLLM on raw throughput at eight concurrent requests with 1K and 2K
inputs and both 128- and 256-token caps. Only three of eight default
comparisons passed the per-request output-length guard. [At one request][c1],
1K throughput was nearly tied. First text was slower at 1K in both modes.

Use an [approved cached snapshot][sources] with its original tokenizer.
[ROCm][rocm] was tested on the Radeon 8060S. [CUDA][cuda] requires
[device 0, SM86][loader] for these snapshots. The 27B [streamed CUDA test][ssd]
does not enable the public route. Only text input and output are supported.

Linux CPU `run` and `serve` use the same indexed originals. One worker
reads verified windows when the payload exceeds the host budget. The 27B
route uses mixed Torch arithmetic with a 32,768-position limit, subject to
host admission. A short request ran at 4 GiB. Only an attention row, not
a whole generation, was tested at the limit. Loading and generation can be slow.
[Independent HF comparisons](../.agents/plans/model-execution/TODO.md#execution-foundations)
matched all logits and committed state at two teacher-forced and three
greedy positions using AVX2. Other CPU kernel choices can round differently.

[Acquire a snapshot](CLI.md#discover-and-manage-model-sources) ·
[Serve on GPU](OPENAI.md#original-source-gpu-serving-policy)

### Quantized · GGUF

| Model · file | ROCm | CUDA | Vulkan | CPU |
|---|:---:|:---:|:---:|:---:|
| Qwen3.5 0.8B · [Q4_K_M][affine] | ● | — | — | ● |
| Qwen3.5 0.8B · [Q8_0][resident] | ● | — | — | ● |
| Qwen3.5 0.8B · [mixed Q4_0][mixed] | ◑ | ◑ | ○ | ● |
| Qwen3.5 0.8B and 2B · [UD-IQ2_XXS and UD-Q2_K_XL](../.agents/plans/serving-and-speculation/TODO.md#serving-and-speculation) | ● | — | — | ● |
| Qwen3.5 0.8B and 2B · [Majipa Q1_0 and IQ1_M](../.agents/plans/serving-and-speculation/TODO.md#serving-and-speculation) | ● | — | — | ● |
| Qwen3.5 2B · [Q4_K_M and Q8_0](../.agents/plans/serving-and-speculation/TODO.md#serving-and-speculation) | ● | — | — | ● |
| Qwen3.5 2B · [mixed Q4_0][mixed] | — | ◑ | — | ● |
| Qwen3.8 27B · [UD-IQ1_M and UD-IQ2_XXS](../.agents/plans/serving-and-speculation/TODO.md#serving-and-speculation) | ● | — | — | ● |
| Qwen3.8 27B · [cached UD-Q4_K_M and Q8_0](OPENAI.md#cached-27b-q4-and-q8-on-linux-cpu-and-rocm) | ● | — | — | ● |

- **CPU:** put the matching `config.json` and `tokenizer.json` beside the file.
  The [Unsloth files][files] (Q4_K_M: 533 MB, Q8_0: 812 MB) use the
  [original Qwen3.5 0.8B][q08] sidecars. File size is not runtime memory.
  [The CPU default matched batched llama.cpp bit for bit][cpu-medium]
  on both files at 1K and 2K, with whole prompts and 31-token scheduler
  slices: **432 greedy decisions including stops and 107,274,240 logits**.
  [At 8,188 input tokens][cpu-8k], both files also matched all **391 decisions
  and 97,093,120 logits**. Cancelled prefill slices did not advance committed
  state; retry and replay matched. Reference: llama.cpp 1.1.1 Haswell, F32 KV,
  no flash attention or weight repacking. The [Q8_0 CPU CLI][q8-long-cli]
  also returned 128 tokens for a 16,389-token prompt. That run checked
  execution, not logit parity. A separate [512-target prose
  comparison][cpu-quality] measured perplexity vs BF16: Q4_K_M +5.25%,
  Q8_0 +0.16%. Neither check establishes general answer quality, throughput
  parity or GPU context coverage. A separate [Unsloth 2B Q8_0 CPU diagnostic][cpu-2b-q8]
  matched all 157 greedy decisions on Standard. [At 8K and 16K][cpu-2b-q8-long]
  it matched all 325 decisions and 80,704,000 logits. Separate public
  CPU `serve` checks on 2B Q8_0 and Q4_K_M used 512-position capacity.
- **GPU:** [Linux ROCm `run`](CLI.md#running-gguf-on-linux-cpu-and-rocm) and
  [`serve`][serve] accept 512–32,768 context positions in steps
  of 256 on Linux gfx1151, subject to memory admission. Output is bounded
  by the configured context; prompt plus output minus one must fit.
  Other GPU GGUF routes stay at 512 positions.
  [Q4_K_M and Q8_0](../.agents/plans/model-execution/TODO.md#execution-foundations)
  each delivered 4,088 + 8 tokens. A separate direct test matched CPU
  ReferenceV1 logits and state at position 4,096. Mixed Q4_0 was checked
  at 512 only. At 0.8B and 2B, all six tested Q8_0, Q4_K_M, Q2 and Q1
  files per size reached 8,192 positions. These are HTTP
  checks, not state comparisons. [Packed prefill][packed] uses 32/16/8/4/2
  positions when admitted, with single-vector decode and odd tails.
  Earlier [2K requests][hashes] were substantially slower than
  [llama.cpp HIP][packed] on the same files; continuations differed.
  The [Vulkan test][vulkan] on RADV covered one input and one output token.
- **27B CPU and ROCm:** use the [Unsloth GGUFs](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
  with the [original 27B][q27] sidecars. UD-IQ1_M and UD-IQ2_XXS ran with
  `run --raw` and [`serve`][serve] on CPU and gfx1151. Two short HTTP
  completions matched llama.cpp text. On CPU, both files matched every
  llama.cpp Haswell logit for a five-token completion prompt and a
  19-token instruction (two decisions each, including the instruction’s
  stop token). Local files load fully into host RAM. Both commands also completed
  short requests on cached UD-Q4_K_M and Q8_0 snapshots under a 4 GiB host
  limit. CPU reads verified rows on demand and can [retain matrices](OPENAI.md#cached-27b-q4-and-q8-on-linux-cpu-and-rocm)
  within spare host capacity. Both cached files matched
  llama.cpp Haswell on every logit over two decisions from a five-token
  prompt, and on [513 inputs for Q4 and 65 for Q8](../.agents/plans/model-execution/TODO.md#qwen-execution-matrix).
  ROCm uploads the full model in windows with a 48 GiB device
  envelope. Both backends served overlapping completions. With automatic
  device admission on gfx1151, all four GGUFs served 8,193 and 16,389
  input tokens plus 32 output tokens at 17,408 context. CPU served those
  lengths with IQ1, cached Q4 and cached Q8. When weights exceed RAM,
  [repeated storage reads](../.agents/docs/CURRENT_BASELINE.md#qwen38-27b-windowed-cpu-extended-histories)
  can make even a single request take tens of minutes. These checks do
  not establish general quality or concurrency.
- **Qwen3.5 one-bit mixes:** Majipa Q1_0 and IQ1_M completed short requests on
  CPU and ROCm, but **none followed the one-word instruction**. Q1_0
  returned only newlines; 0.8B IQ1_M text differed between backends.
  For this 19-token instruction, all four CPU files matched llama.cpp
  Haswell on every logit over eight greedy decisions. The poor CPU replies
  also occur upstream. On 0.8B IQ1_M, ROCm matched every logit from
  CPU ReferenceV1 over those same eight decisions. ReferenceV1 and the
  default CPU arithmetic selected different first tokens.
  On gfx1151, 0.8B Q1_0 delivered 8,184 + 9 and 16,389 + 8. It matched
  CPU ReferenceV1 state and logits at 8,192 and 16,640 positions in
  separate checks.
  This is execution coverage, not a recommendation for text quality.
- **Qwen3.5 Q2 mixes:** Unsloth UD-IQ2_XXS uses Q5_K for the tied
  embedding and output, UD-Q2_K_XL uses Q6_K. On a short completion
  at 512-position capacity, CPU and ROCm agreed for each file. Only the
  two 2B files followed the one-word instruction exactly. No general
  accuracy claim. Both 2B mixes also served 2,047- and 4,095-token prompts
  with two outputs on gfx1151; 2B Q1_0 did the same but returned spaces.
- **File mix matters.** Q4_K_M also uses Q5_K, Q6_K and Q8_0. The
  [CUDA-tested files][batch] use Q4_0 and Q8_0, plus Q4_1 and Q6_K on 2B.
  A supported [weight type](KERNELS.md#quantization) is not a tested checkpoint.

```sh
zerogravity run ./Qwen3.5-0.8B-Q4_K_M.gguf "Explain Rust ownership." --backend cpu
```

[CPU options](CLI.md#start-and-run) · [ROCm example][serve] ·
[Exact files and sizes][inputs]

#### CPU performance on Qwen3.5 0.8B

These comparisons used the earlier ReferenceV1 arithmetic. Each row
compares two Rust implementations, not Rust against llama.cpp.

| Change | Work measured | Q4_K_M time saved | Q8_0 time saved |
|---|---|---:|---:|
| [Grouped attention][cpu-grouped] | 1K / 2K prefill | 26–32% / 36–44% | 23–24% / 33–36% |
| [Batching][cpu-batch] vs serial | 131-token prefill | 37% | 25% |
| [Four-token tiles][cpu-mm] vs batched dots | 131-token prefill | 9–16% | 27–31% |
| [Decode tuning][cpu-mv] after [recurrence][cpu-gdn] and [attention][cpu-pv] changes | Short four-thread forward, median | 18–26% | 21–23% |

The changes preserved final Rust logits and state in their respective
checks. The [earlier cross-engine timings][cpu-timing] still favored
llama.cpp. See [kernel measurements](KERNELS.md#measurements) for
timing boundaries and baselines.

### Qwen4-35B-A3B

On Linux, use [two verified snapshots in the same cache](CLI.md#qwen4-text-snapshots).
The name selects the weight manifest; the loader also requires the matching
original configuration and tokenizer. Explicit cache names take precedence.

| Name | Weights | CPU | ROCm (gfx1151) |
|---|---|:---:|:---:|
| `qwen4-35b-a3b` | Indexed BF16 | ● | ● |
| `qwen4-35b-a3b-q8` | UD-Q8_K_XL | ● | ● |
| `qwen4-35b-a3b-q4` | UD-Q4_K_XL | ● | ● |
| `qwen4-35b-a3b-iq2` | UD-IQ2_XXS | ● | ● |
| `qwen4-35b-a3b-iq1` | UD-IQ1_M | ● | ● |

- [Run or serve](OPENAI.md#managed-indexed-and-qwen4-text-on-linux) with one
  worker. Auto chooses CPU. Explicit ROCm runs forward arithmetic and state
  on the GPU. Sessions share immutable device weights; only unplaced
  matrices use host-managed windows. The host still coordinates token
  history and intermediate transfers. ROCm batches recurrent updates,
  causal attention, pooled keys and dilated convolution during prefill.
  When complete tiles fit, [stream mixing and expert projections](../.agents/docs/CURRENT_BASELINE.md#qwen4-35b-a3b-rocm)
  can keep their intermediate activations on device. No silent CPU fallback. Both require a
  CPU-enabled build.
- CPU GGUF can share verified dense weights and complete expert matrices
  in RAM. It budgets for all active sessions and one prompt batch first.
  More slots or a longer context can leave less room for weights and
  increase storage traffic. Lookup tables remain streamed.
- Text only. Chat uses the native high-effort frame and returns only the
  answer. Reasoning counts toward `--max-tokens` (128 by default for Qwen4
  CLI chat). A short cap can yield no visible text. Use `--raw` for literal
  completions. No tools, vision, speculative decoding or prefix sharing.
- Public checks covered short generation on every listed pair and
  [1K and 2K prompts with 32 output tokens](../.agents/docs/CURRENT_BASELINE.md#qwen4-35b-a3b-cpu)
  on all four GGUFs on both backends. CPU IQ1 also completed 8,189 and
  16,378 input tokens with 64 generated tokens each. These checks do
  not establish interactive speed or general answer quality.

**CPU reference checks.** Each two-file [GGUF checkpoint][q4gg] used
the [original text configuration and tokenizer][native-q4] from a
[separately verified source][supplier]. Rust and llama.cpp 1.1.1 Haswell
each generated a greedy continuation from the same 27-token, single-user
high-effort prompt. Both stopped at `<|im_end|>` (248046). For each file
pair, the two engines matched on every decision, every finite FP32 logit
and every output byte. Q4 and Q8 produced different continuations.

| Split GGUF | Decisions including stop | Matching logits | Visible tokens | Output bytes |
|---|---:|---:|---:|---:|
| [UD-Q4_K_XL][stop-q4] | 102 | 25,328,640 | 101 | 454 |
| [UD-Q8_K_XL][stop-q8] | 119 | 29,550,080 | 118 | 534 |

- **Q4:** [short prompts][short-q4] also checked rollback, recurrent
  state and KV appends. The [per-layer embedding][source-q4] uses IQ4_NL,
  not Q4_K. [Sparse decoding][sparse-q4] matched through
  2,066 consumed tokens. A fresh 2,083-token prefill and continuation
  matched all eight readouts through 2,090, including with
  [grouped expert dispatch][dispatch-q4].
- **Q8:** the per-layer embedding uses Q8_0. With
  [512 KiB authentication chunks][extent], the streamed path matched
  Haswell on [2,083-token sparse prefill and seven feedback steps][sparse-q8].
  Tail cancellation and feedback retry passed. [Compact retained output weights][retain-q8]
  admitted a 256-slot session at 3 GiB and matched Haswell through stop.
  Streaming stays default. [Sparse state replay][state-q8] matched Haswell
  on captured layer inputs. Independent session roots were not compared.
- **Private SDK:** [Q4 with retained output weights][retain-q4] and
  [streamed Q8][sdk-q8] both passed pressure refusal, cancellation,
  retry, shutdown and release under a 3 GiB host budget. The
  [542-token Q4 prompt][batch-q4] left only 2.66 MiB at the largest
  sampled reservation. This is not peak memory or a concurrency guarantee.
- **Q8 text history:** one [native high-effort conversation][chat-q8] matched
  llama.cpp's 57 prompt IDs and all 119 visible output bytes through stop.
  Separately, [two ~2K histories][chat-c2-q8] ran concurrently at 3 GiB
  with correct answers and natural stops, but took ~34 minutes to first
  token. Neither check establishes general concurrency or chat quality.

## Previews and diagnostics

The following results **do not enable public `run` or `serve`**.
A matching output checks a specific model, input and arithmetic profile,
not general answer quality or serving speed.

### Dynamic FP8

**Qwen3.5 0.8B Base · [Surogate SafeTensors][fp8].** This CPU diagnostic
quantizes activations at runtime for the checkpoint's FP8 weight matrices
(W8A8). It is not a GGUF chat checkpoint. Rust and the [ordered PyTorch
reference][fp8-long] chose their own next tokens. The diagnostic counts
the final selection but does not feed it back. EOS here is the model's
text-config stop, not necessarily the tokenizer's chat stop.

|         Prompt tokens |  Greedy decisions | Tokens consumed | Matching FP32 logits |
| --------------------: | ----------------: | --------------: | -------------------: |
|                   132 |  54 including EOS |             185 |           45,939,200 |
|                 1,029 |      128 at limit |           1,156 |          287,057,920 |
| [2,053][fp8-standard] | 232 including EOS |           2,284 |           57,610,240 |
|       [4,231][fp8-4k] | 193 including EOS |           4,423 |           47,925,760 |
|       [8,188][fp8-8k] | 106 including EOS |           8,293 |           26,321,920 |

The first two runs compared every input position. The others compared
the last prompt position and each feedback step. All 42 state domains
matched at every sampled position, including ten in the 8K run.
[Standard prefill][fp8-prefill] also matched the full-readout Rust control.

For [8K][fp8-8k], each side resumed its own state. PyTorch compiled the
ordered FP8 dot and used eager attention. The native tokenizer matched
all 8,188 IDs on the rendered input, but its chat template produced
8,184. On the tested sequence the chat stop came at decision 104,
two decisions before the model stop. This is not chat qualification.

A [private SDK test][fp8-sdk] matched the reference on two short raw
inputs, one already rendered with the checkpoint template. It rejected
implicit chat. In the rendered case, the chat delimiter counted as a
completion token but added no text. Model EOS did not count. Streaming
and non-streaming both returned `Paris\n` with three completion tokens.
The worker uses a [Qwen CPU session][fp8-session] per request.
Cancelling a decode left the session's state and next token intact
for retry in the model test. SDK cancellation still ends the request.
On Linux the [private loader][fp8-prepare] verifies the snapshot,
selects the weight and sidecars by path and role, and checks the
model stop against the Base tokenizer. [Worker startup][fp8-startup]
checks caller limits and cancellation before publishing the route.
A rejected context left the same runtime available for a shorter
request. This loader is internal and only tests call it.

On [isolated loopback][fp8-http], the SDK server returned both short
raw completions as JSON and as streamed events. Text, token counts
and finish reasons matched the SDK. Closing one stream left the
other intact. Stopping the listener cancelled its stream without
cancelling a direct SDK request.

[SDK discovery and `/health`][fp8-info] reported the verified cache
snapshot, native CPU execution, all 24 layers on CPU and the source
reservation. The model list and detail agreed on the configured limits
(2,048 context, six output tokens). Chat, Responses and conversation
token counting returned 400 `raw_only`. Realtime returned 404. None
started a worker request.

[Under a 2 GiB host budget][fp8-http-load], an HTTP stream matched
the SDK on all 12 output IDs and text for 1,005 input tokens. In
a separate run with memory pressure, one request failed after the
stream opened and another returned HTTP 503 before streaming. A
122-token peer finished unchanged. [After pressure release][fp8-output],
a 7,680-token cap worked on four and eight cores but initially failed
with all 16 logical CPUs visible.

The [verified Base tokenizer][fp8-width] decodes to at most 128 bytes
per token. Using this bound instead of 384 saves 64,881,664 reserved
bytes at that cap. All three configurations passed at 2 GiB. JSON and
streaming returned the same three tokens before the model stopped.
This tests admission, not generation of 7,680 tokens. Detailed token
observations still require a cap of 512 or less.

[With a raw whitepaper prefix][fp8-sustained], ordinary JSON and
streaming matched an observed 128-token SDK completion. A short
request finished while the longer stream was still advancing.
In a longer run, one stream disconnected and the other finished.
It matched a separate JSON response byte for byte (2,336 bytes).
Both reported 576 output tokens. The same long comparison passed
with [all 16 logical CPUs visible][fp8-width]. The model repeated
a heading, so this checks delivery, not answer quality.

[Ordinary CPU loading][fp8-eligibility] rejects this checkpoint even
with `--raw`. Offline `run` reports `unsupported`; `serve` reports
`unsupported_source_route` before starting a listener. The managed
snapshot resolves, but the CPU loader expects GGUF. Neither command
converts the weights or falls back to another model.

The [private SDK][fp8-workloads] matched ordered PyTorch on all 12
generated IDs and the decoded text for a 1,005-token input. One worker
also interleaved two 122-token inputs. Both matched their isolated
results and PyTorch. Cancelling one after both had generated two
tokens left the other's text and usage unchanged.

Under [host memory pressure][fp8-pressure], the worker rejected one
request after 18 prompt tokens, before its first output. The other
request finished unchanged. The rejected request then succeeded without
raising the budget or removing the pressure. This tested reservations
on a 4 GiB host budget, not a minimum memory requirement.

With a [2 GiB budget from startup][fp8-cold], four available cores
served the two 122-token requests together and the 1,005-token request
alone. In a [mixed pair][fp8-mixed] the short request finished while
the worker was still reading the longer prompt (134 of 1,005 tokens).
Both returned their isolated results. Cancelling the longer request
in a separate run left the short result unchanged.

The [same pair][fp8-full-mixed] passed with all 16 logical CPUs
visible and four Rayon threads. In a separate HTTP test, the client
with the longer prompt disconnected before receiving a token.
A queued request started in the freed slot before the short response
finished. Both surviving streams matched their controls.

With [two active requests and two waiting][fp8-queue], the worker
continued generating text and reading the other prompt. It refused
another request with `429 queue_full`. Both waiting requests and a
retry completed while the worker was still reading that prompt.
All five results matched their controls at 2 GiB.

The tokenizer reserves regex caches per visible CPU, even with only
four inference threads. The approved Split expression needs [two
save slots][fp8-eight], a [bounded stack][fp8-stack] and [initialized
reverse caches][fp8-split]. Its four [forward searches][fp8-classes]
each match a single Unicode character. Reserving space only for
reachable states saved 581,835,268 bytes
with 16 logical CPUs visible. These are SDK reservations, not RSS.

[Two 448-token inputs][fp8-histories] and [two 996-token
inputs][fp8-prefill] matched all 64 outputs per request from their
isolated runs at 2 GiB. The latter retrieved the right code after a
name swap. At 1.5 GiB, the worker delivered 64 outputs after 2,496 inputs.
At 2 GiB, the private SDK delivered [8,128 + 64][fp8-sdk-8k] in
155.45 s. A separate profiled run timed out at 165 s. With [two
concurrent 1,984-token prompts][fp8-sdk-pair], both 64-token streams
matched isolation. These are delivery checks, not model-quality scores.

On separate short inputs, Rust matched the [ordered reference][fp8-order] on 39
of 39 top choices and four-thread PyTorch `bmm` on 37 of 39. The latter sums
products in a different order.

A separate [host fit check][fp8-fit] ran 4,423 tokens through EOS with
an independent Standard root still live. Both terminal drafts fit under
one budget; pressure refusal, cancellation, retry and release passed.
The private FP8 diagnostic allows up to 9,216 positions and 256 MiB of
encoded state. These limits do not guarantee a fit. The 8,188-ID
numerical replay used a 2 GiB [host budget][fp8-host] for weights,
live state, drafts, readouts and scratch. This is not a process
memory limit. In a [two-request
check][fp8-pairs], drafts at 7,824 and 8,064 tokens fit together.
Two at 8,064 did not. Once the first request committed and the last
reader released its old state, the second request retried with identical
logits and state.

Against the [original BF16 control][fp8-quality], FP8 perplexity was
1.06% higher on 512 prose targets (473 matching top choices). On
[three other excerpts][fp8-more], it was 1.37% higher. The models agreed
on 372 of 384 top choices and each predicted 245 targets correctly.

With [independent greedy generation][fp8-raw], FP8 and BF16 produced
identical text on two of eight 64-token prefixes. Neither reproduced
a full 64-token source continuation. [Extending the prefixes to 192
tokens][fp8-context] did not consistently reduce repetition. With
more context, FP8 repeated more four-token sequences on the whitepaper
and fewer on Rust. BF16 did the reverse. Both still repeated a section
heading and Rust field declarations.

On a [4,032-token whitepaper prefix][fp8-4k-repeat], FP8 repeated
39 of 61 four-token windows and BF16 repeated three. Given the FP8
history, BF16 also preferred the last 53 tokens of the loop. Neither
model generated a stop token.

In [short registers and Rust maps][fp8-records], both models retrieved
the exact code for all eight queries, even after the requested code
changed. Editing another row left the answer intact. Reversing the names
while leaving the codes in place changed every answer correctly.
Only 15 of 32 full continuations matched, and both models sometimes
repeated the correct sentence. The score covers the first quoted field,
not general answer quality or public serving eligibility.

With [11 distractors][fp8-retrieval] and [31 distractors][fp8-register],
both models returned Cedar's exact code before and after the change.
In the larger register, swapping just two names moved Cedar from row
3 to 16. Both returned its new code. BF16 later gave York's code to
“Oak,” which wasn't in the register. On one 2 GiB CPU worker, every
interleaved FP8 stream matched its isolated tokens, text, usage and
finish reason.

### Other diagnostics

The 0.8B low-bit GGUF trials used local requantizations. The 2B AXERA
NVFP4 file is a published checkpoint.

| Model · task | Tested on | Scope |
|---|---|---|
| Qwen3.5 0.8B · [split GGUF][split] | CPU | All 320 tensors matched the original Q8_0 after a local split. File reads only. |
| Qwen3.5 0.8B · [low-bit GGUF][low] | CPU, ROCm | Q1_0, Q2_0, mixed Q2_K/Q3_K, IQ4_NL and IQ4_XS. Execution only, not a quality check. |
| Qwen3.5 0.8B · [ternary GGUF][ternary] | CPU, ROCm | TQ1_0 and TQ2_0 projections with a tied Q6_K embedding and output. Execution only. |
| Qwen3.5 0.8B · [Q5 GGUF][q5] | CPU, ROCm | Q5_0 and Q5_1 projections, tied Q6_K embedding and output. Execution only. |
| Qwen3.5 0.8B · [IQ grids and MXFP4][grids] | CPU, ROCm | One FFN up projection per new format in a Q8_0 file. Execution only. |
| Qwen3.5 2B · [AXERA NVFP4 GGUF][scaled] | CPU | All 187 scaled projections, including a separate readout. Direct state and logits matched Haswell at samples through 8K and all 128 greedy decisions matched. Private SDK text matched Haswell through 16K, not the default Zen 4 control at 1K–8K. Raw HTTP completion checked. No product route. |
| Qwen3.5 0.8B · [GGUF output scales][scaled] | CPU | Derived Q8_0 prefill and decode matched Haswell. |
| Granite Docling · [F8_E4M3 GGUF tensors][scaled] | CPU | All 312 matrices, sampled embedding rows and every patch filter channel matched GGML Haswell. Tensor export only, not a runnable model. |
| Qwen3.5 0.8B · [mixed GGUF][cpu] | CPU | Q5, IQ and MXFP4 projections in one file. |
| Gemma 4 E2B-it · [plain text][gemma] | CPU, ROCm | Bounded generation tests with the original weights. No public chat route. |
| Gemma 4 E2B-it · [speech][api] | CPU | Transcription and translation of synthesized speech via test adapters only. |
| BERT · [embeddings][api] | CPU | Synthetic fixture only. Trained MiniLM-L6-v2 remains unverified. |

#### Qwen4 component checks

These smaller controls complement the real checkpoint tests above.

| CPU control | What it checked |
|---|---|
| [Per-layer embeddings][ple] and [sparse indexer][qsa] | Integer addresses, [bounded gathers][gathers-q4], [scaled lookups][ple-scale] and causal masks. Exact indexer ties can differ from PyTorch. |
| [Three-block traversal][walk] | GDN, sparse attention, [residual streams and experts][streams]. All 272 synthetic logits within 1e-5 of the independent control. [Vector][prompt-q4] and [logical GGML][logical-q4] prefill checked separately. |
| [Dense][dense-q4] and [routed scales][routed-q4] | Synthetic scaled projections preserved all 272 logit words. Three expert scale layouts checked by ID. [Floating-point reductions][dots-q4] also checked against Haswell. |
| [State admission][state-q4] | Synthetic reservations for 8,192 or 16,387 positions, with 17 tokens executed. Refusal, retry and release. |
| [Greedy generation][generate-q4] | [Paired snapshots][pair-q4], [resumable prefill][resume-q4], [worker handoff][worker-q4], [UTF-8 streaming][utf8-q4], both stops and backpressure. |

## Model roadmap

### Next

1. GGUF: extend scaled coverage to F8_E4M3 models, more sources and longer
   contexts. Qualify GPU execution and cancellation independently.
2. [Dynamic FP8](#dynamic-fp8): extend quality and concurrent context
   checks beyond [private 2.5K generation][fp8-classes]. Device and
   product eligibility remain open.
3. [Qwen4-35B-A3B][q4]: extend text and tokenizer checks, assess
   concurrent memory use and longer CPU and ROCm sessions. [Qwen3.8-Flash-Next][flash] is a separate, later target.

See the [execution checklist][execution] for the remaining checks.
The tables below group candidates by task, not delivery order.
They do not imply current support.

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

[execution]: ../.agents/plans/model-execution/TODO.md#execution-foundations
[cpu-timing]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#tuned-cpu-comparison
[supplier]: ../.agents/plans/model-acquisition/README.md#explicit-components
[source-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q4-text-composition
[short-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#corrected-short-cpu-traces
[stop-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#framed-natural-stop
[stop-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-text-composition
[dispatch-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#cross-tile-expert-dispatch
[retain-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#private-sdk-readout-admission
[batch-q4]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#full-batch-retained-prefill
[sdk-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-private-sdk
[chat-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#native-q8-conversation
[chat-c2-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#concurrent-2k-q8-conversations
[extent]: ../.agents/plans/model-execution/evidence/SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight
[q8-long-cli]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#q8_0-long-cli--22-dec
[fp8-order]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-replay-and-recovery--16-dec
[fp8-host]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec
[fp8-prefill]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#state-only-prefill-and-decode--16-dec
[fp8-long]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-context-and-state-fit--16-dec
[fp8-workloads]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-workloads--23-dec
[fp8-pressure]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sdk-host-pressure--23-dec
[fp8-eight]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#eight-core-sdk-fit--23-dec
[fp8-output]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#large-output-reservations--23-dec
[fp8-width]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#base-output-width-and-full-mask-http--23-dec
[fp8-sustained]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#sustained-http-output--23-dec
[fp8-cold]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cold-sdk-fit--23-dec
[fp8-sdk-8k]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#shared-qkv-and-eight-position-attention--26-dec
[fp8-sdk-pair]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#concurrent-2k-delivery--26-dec
[fp8-histories]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-sdk-histories--23-dec
[fp8-split]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-reverse-cache-and-wider-sdk-fit--23-dec
[fp8-queue]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-sdk-queue--23-dec
[fp8-mixed]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#mixed-length-sdk-requests--23-dec
[fp8-full-mixed]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#full-mask-mixed-prefill--23-dec
[fp8-session]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#model-owned-session--23-dec
[fp8-prepare]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#verified-cpu-preparation--23-dec
[fp8-startup]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-worker-startup--23-dec
[fp8-http]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-loopback-completions--23-dec
[fp8-info]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-cpu-capabilities--23-dec
[fp8-http-load]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-http-under-load--23-dec
[fp8-eligibility]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#cpu-product-eligibility--23-dec
[fp8-standard]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-standard-replay--16-dec
[fp8-4k]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#independent-4k-replay--17-dec
[fp8-8k]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#segmented-8k-replay--22-dec
[fp8-sdk]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#private-sdk-completion--22-dec
[fp8-fit]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-prompt-and-concurrent-host-fit--16-dec
[fp8-pairs]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#overlapping-8k-drafts--22-dec
[fp8-quality]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#bf16-quality-comparison--17-dec
[fp8-more]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#additional-bf16-samples--22-dec
[fp8-raw]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-continuations--23-dec
[fp8-4k-repeat]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#raw-4k-repetition--26-dec
[fp8-context]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#longer-raw-context--23-dec
[fp8-records]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#paired-record-retrieval--23-dec
[fp8-retrieval]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#retrieval-under-load--23-dec
[fp8-classes]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#anchored-split-and-longer-sdk-context--24-dec
[fp8-prefill]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#ordered-cpu-prefill--24-dec
[fp8-stack]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#split-stack-and-2k-capacity--23-dec
[fp8-register]: ../.agents/plans/model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#32-row-retrieval-under-load--23-dec
[hashes]: ../.agents/plans/model-execution/evidence/ROCM_HIP_LAUNCH_HASHES_2026-12-14.md
[packed]: ../.agents/plans/model-execution/evidence/ROCM_GGUF_MATRIX_2026-12-14.md
[q08]: https://huggingface.co/Qwen/Qwen3.5-0.8B
[q2]: https://huggingface.co/Qwen/Qwen3.5-2B
[q27]: https://huggingface.co/Qwen/Qwen3.8-27B
[sources]: ../crates/zerogravity/src/qwen35_source/source_inventory.rs
[rocm]: ../.agents/plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md#actual-baseline-results
[native2b]: ../.agents/docs/CURRENT_BASELINE.md#unpadded-decode
[c1]: ../.agents/docs/CURRENT_BASELINE.md#four-model-comparison-scope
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
[cpu-8k]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#8k-cpu-gguf-and-cancellation--16-dec
[cpu-2b-q8-long]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-8k-and-16k
[cpu-2b-q8]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#unsloth-2b-q8_0-at-standard--17-dec
[cpu-quality]: ../.agents/plans/model-execution/evidence/CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#bf16-quality-comparison--17-dec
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
[state-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-state-replay
[sparse-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-sparse-prefill-and-retry
[retain-q8]: ../.agents/plans/model-execution/evidence/QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-compact-retained-readout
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
