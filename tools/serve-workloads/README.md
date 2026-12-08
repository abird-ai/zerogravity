# Realistic serving workload profiles

The old 47-input/3-output integer-continuation prompt remains a historical
exact-dispatch and correctness witness, not a current performance gate.
**Micro and Short are the default rapid performance profiles.** All five remain
available; Everyday, Standard and Long require explicit selection:

| Profile | Input tokens (rendered target) | Output cap |
|---|---:|---:|
| micro | 32 | 8 |
| short | 128 | 128 |
| everyday | 1,024 | 128 |
| standard | 2,048 | 256 |
| long | 16,384 | 256 |

The micro questions are concise natural-language tasks. Other profiles use
different natural sentence/paragraph excerpts from the frozen engineering
review packet, with a brief explanatory or analytical task. The packet
contains the project's own `docs/WHITEPAPER.md` and
`docs/ENGINEERING_SPECIFICATION.md` as of `db3106d6`, not new runtime
instructions, model-generated filler, duplicated random token sequences,
or external downloads. It is supplied as document content to the model.
Generated prompts have distinct task/excerpt pairs, not necessarily disjoint
documents. Use a different local corpus via `--corpus` if appropriate.

## Prepare once

Use a Python environment with the existing Transformers tokenizer tooling
(e.g. the cached vLLM environment). No production dependency or network
download is introduced.

```sh
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-c1 --requests 3
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-c8 --requests 8
# Explicit extended checkpoint (not part of rapid feedback):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-extended --requests 3 --profiles everyday standard long
```

Each profile writes standard `workload.v1` JSON and a distinct unmeasured
warmup prompt. Retain the generated directory and manifest with the comparison
results. Actual token counts include the original chat template; accept
approximately ±5% (at least two tokens for micro), not synthetic exact padding.
The Qwen3.5 template is rendered with `enable_thinking=False`, including its
empty thinking block. For another model inspect the actual rendered template;
not all templates honor that parameter. Tokenizer files, corpus, and measured
prompt digests are recorded. Both servers receive the **same pre-rendered
raw completions prompt**, without applying chat framing again.

## Compare

Use the original weights and tokenizer, same physical device, BF16,
equivalent active/concurrency/context bounds and optimized provider settings.
Context must accommodate the longest actual input plus its output cap
(e.g. 18,432 for the long profile). Verify actual admission; a policy refusal
is not a speed result. For the primary uncached profile disable prefix reuse
where supported (vLLM `--no-enable-prefix-caching`; native Qwen HIP does not
enable the CUDA paged prefix cache). Use distinct warmup/measurement prompts
and the same greedy temperature 0/top_p 1/n 1 for both. Natural EOS is allowed.

```sh
python tools/serve-compare.py \
  --zg-model source --vllm-model source \
  --zg-endpoint http://127.0.0.1:8000 --vllm-endpoint http://127.0.0.1:8001 \
  --request-kind completions --comparison-mode realistic --closed-loop-workload \
  --workload /tmp/zg-workloads-c1/short.json \
  --warmup-prompt-file /tmp/zg-workloads-c1/short.warmup.txt \
  --concurrency 1 --max-tokens 128 --repetitions 1 \
  --zg-source-sha256 VERIFIED_SOURCE_SHA --vllm-source-sha256 VERIFIED_SOURCE_SHA \
  --zg-tokenizer-sha256 VERIFIED_TOKENIZER_SHA --vllm-tokenizer-sha256 VERIFIED_TOKENIZER_SHA
```

Use `--closed-loop-workload` to dispatch distinct prepared prompts successively
at C1, or refill bounded concurrency at C8, instead of offering all prompts
at time zero and including artificial client queueing in TTFT. Nonzero
scheduled arrivals are rejected in closed-loop mode; the existing open-loop
workload behavior is retained without that flag.

Use the existing `--provider-lifecycle` launch specification for serialized
owned foreground providers on one GPU; do not launch both on the same GPU
simultaneously. Existing ABBA/BAAB controls remain; repetition 1 is quick,
repetition 2 includes the reverse order. Warmups use the profile's cap.
Lifecycle and hardware admission policies remain unchanged. Measure on the
same pinned provider/runtime versions; record source, tokenizer, model,
configuration, cache policy, and context/active limits.

The default `exact` comparator is unchanged. In `realistic` mode output text
and token equality are still recorded in the original fields; they do not
gate the new `summaries[].realistic` result. It reports actual input token
equality, output-length ranges and means, capped completions, TTFT, latency,
reported output tokens per offered second, and a post-first-text time per
additional reported token estimate. The last estimate includes delivery and
terminal overhead, not true token ITL. The workload ratio is withheld if
input/usage/source attestation is incomplete or any request's observed
output lengths differ by more than max(2 tokens, 20% of the maximum).
Raw measurements remain visible even when lengths diverge. This is
reported-work comparability, not mathematical or quality equivalence.
Prefix-cache observations and optional provider snapshots stay separate;
do not infer prefill throughput solely from TTFT or memory/active counts
from requested limits.

## Select only useful cells

`serve-matrix.py` accepts its existing full canonical/ragged matrix, or
the same schema with only explicit context cells. Example (replace
`compare_argv` with the common comparison and lifecycle/source flags):

```json
{
  "schema": "zerogravity.serving.comparison-matrix.v1",
  "compare_argv": ["--zg-model", "source", "--vllm-model", "source",
    "--request-kind", "completions", "--comparison-mode", "realistic",
    "--closed-loop-workload", "--max-tokens", "256"],
  "context_cells": [
    {"name": "micro-c1", "workload": "/tmp/zg-workloads-c1/micro.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/micro.warmup.txt", "concurrency": 1},
    {"name": "short-c1", "workload": "/tmp/zg-workloads-c1/short.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/short.warmup.txt", "concurrency": 1},
    {"name": "micro-c8", "workload": "/tmp/zg-workloads-c8/micro.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/micro.warmup.txt", "concurrency": 8},
    {"name": "short-c8", "workload": "/tmp/zg-workloads-c8/short.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/short.warmup.txt", "concurrency": 8}
  ]
}
```

Run with `python tools/serve-matrix.py --matrix /path/to/matrix.json --output /path/to/results.json`.
The explicit form does not expand to a compulsory 12-cell concurrency
campaign. Rapid feedback defaults to Micro32+8 and Short128+128 at C1
and the active cohort being optimized (C8 for current resident decode;
C16/C32/C64 during X2-06 when actual fit permits). Use three measured requests
per C1 sample and one full population at the selected cohort; smaller smoke
samples are useful but not a general performance claim. Freeze the prepared
workload and provider settings once per comparison, rather than regenerating
different excerpts for each implementation. Compare the current candidate
against a matched native control; refresh the pinned optimized vLLM baseline
at meaningful checkpoints under identical workload and fit. Keep TTFT,
reported output throughput, actual output lengths and post-first-text
generation latency separate. Natural EOS remains allowed; the 128-token
output cap is not a guarantee of 128 produced tokens.

Everyday, Standard and Long are explicit prefill/context or milestone
measurements, not required after every optimization. The original2B C1
smoke measured Micro/Short throughput at only 76.0%/75.0% of vLLM and
Long TTFT at 9.8x vLLM; the historical47+3 results do not establish general
serving parity. Do not run physical performance workloads during routine
source-free checks. Existing exact correctness witnesses remain separate.
