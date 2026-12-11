# Realistic serving workload profiles

The old 47-input/3-output integer-continuation prompt remains a historical
exact-dispatch and correctness witness, not a current performance gate.
**Optimize for real workloads, not tiny-request scores.** Canonical
workload IDs name nominal input and output cap; ordinary grouping is by
input size, with Extended reserved for exceptional output length.
Default corpus preparation is In1k-Out128 and In2k-Out256.
All ten profiles are available. Short is below1K, Medium1K–8K inclusive,
Long above8K, except the Extended In64k-Out16k stress case.

|Group|Canonical ID|Rendered input target|Output cap|Context incl. +5% headroom*|
|---|---|---:|---:|---:|
|Short|In32-Out8|32|8|1,024|
|Short|In128-Out128|128|128|1,024|
|Medium|In1k-Out128|1,024|128|2,048|
|Medium|In2k-Out256|2,048|256|3,072|
|Medium|In8k-Out256|8,192|256|9,216|
|Long|In16k-Out256|16,384|256|18,432|
|Long|In32k-Out512|30,720|512|32,768|
|Long|In32k-Out1k|30,720|1,024|33,792|
|Long|In64k-Out1k|61,440|1,024|65,536|
|Extended|In64k-Out16k|61,440|16,384|80,896|

*Rounded to 1024 tokens. These are workload bounds, not provider
eligibility or required physical memory. The 32K/64K nominal input IDs
preserve the existing rendered targets and exact historical prompts.
Actual input+cap for every warmup and measured request must fit.
Legacy CLI aliases micro/short/everyday/standard/extended/long/long32/long64
map respectively to the original eight canonical IDs (new filenames and
request IDs always canonical). Older raw records retain their original
names; rename labels, never mutate the measured prompt or output cap.
A cap override is a distinct workload (e.g. In2k-Out64), not a
full-cap In2k-Out256 measurement.

The In32-Out8 questions are concise natural-language tasks. Other profiles use
different natural sentence/paragraph excerpts from the frozen engineering
review packet, with a brief explanatory or analytical task. The packet
contains the project's own `docs/WHITEPAPER.md` and
`docs/ENGINEERING_SPECIFICATION.md` as of `db3106d6`, not new runtime
instructions, model-generated filler, duplicated random token sequences,
or external downloads. It is supplied as document content to the model.
Generated prompts have distinct task/excerpt pairs, not necessarily disjoint
documents. The 32K/64K variants append the frozen `engineering-long.md`
supplement to that original corpus: eleven additional architecture, compiler,
memory, state, device, scheduler, numerics, cost and distributed-execution
documents from `.agents/docs` at the same `db3106d6` cutoff (trailing
line whitespace removed). No change to the original eight profiles'
prompts. The Out512/Out1k cases request about300/600 words; the same
nominal32K input target lets us study the512->1024 output transition
without a redundant Out2k tier. Answer instructions differ, so this is
not a controlled identical-prompt cap-only A/B. In64k-Out16k requests
a detailed multi-section engineering review, about9600 words, without
repetition or forced output. Each profile records its actual corpus hash;
the top-level corpus hash remains available when all profiles use one corpus.
Use a different local corpus via `--corpus` if appropriate.

## Prepare once

Use a Python environment with the existing Transformers tokenizer tooling
(e.g. the cached vLLM environment). No production dependency or network
download is introduced.

```sh
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-c1 --requests 3
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-c8 --requests 8
# Fast iteration / fixed-cost and small-request diagnosis:
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-rapid --requests 3 --profiles In32-Out8 In128-Out128
# Context-scaling checkpoint (select useful cells, not a compulsory matrix):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-extended --requests 3 --profiles In1k-Out128 In2k-Out256 In8k-Out256 In16k-Out256
# Large-context checkpoints (larger routes need qualification):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-large --requests 8 --profiles In32k-Out512 In32k-Out1k In64k-Out1k In64k-Out16k
```

Each profile writes standard `workload.v1` JSON and a distinct unmeasured
warmup prompt. Retain the generated directory and manifest with the comparison
results. Actual token counts include the original chat template; accept
approximately ±5% (at least two tokens for In32-Out8), not synthetic exact padding.
The Qwen3.5 template is rendered with `enable_thinking=False`, including its
empty thinking block. For another model inspect the actual rendered template;
not all templates honor that parameter. Tokenizer files, corpus, and measured
prompt digests are recorded. Both servers receive the **same pre-rendered
raw completions prompt**, without applying chat framing again.

## Compare

Use the original weights and tokenizer, same physical device, BF16,
equivalent active/concurrency/context bounds and optimized provider settings.
Context must accommodate the longest actual input plus its output cap
(e.g. 18,432 for In16k-Out256). Verify actual admission; a policy refusal
is not a speed result. For the primary uncached profile disable prefix reuse
where supported (vLLM `--no-enable-prefix-caching`; native Qwen HIP does not
enable the CUDA paged prefix cache). Use distinct warmup/measurement prompts
and the same greedy temperature 0/top_p 1/n 1 for both. Natural EOS is allowed.

```sh
python tools/serve-compare.py \
  --zg-model source --vllm-model source \
  --zg-endpoint http://127.0.0.1:8000 --vllm-endpoint http://127.0.0.1:8001 \
  --request-kind completions --comparison-mode realistic --closed-loop-workload \
  --workload /tmp/zg-workloads-c1/In1k-Out128.json \
  --warmup-prompt-file /tmp/zg-workloads-c1/In1k-Out128.warmup.txt \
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
Raw measurements remain visible even when lengths diverge. The separate
`realistic.equal_output_normalization` comparison uses actual totals for
each adjacent A/B or B/A pair. Let n be the matched request count, S
the smaller actual output total and L the larger. The shorter population
keeps its real latency, offered window and throughput. Only the longer
one is estimated at S tokens: keep each observed TTFT and client backlog;
scale post-first-text service intervals by (S-n)/(L-n). For C1 serial
closed-loop, subtract the sum of saved service durations from the measured
window. For one concurrent wave, subtract the change in its latest
completion, preserving actual dispatch offsets and client overhead.
Compute estimated tokens/s = S / estimated offered window. If totals are
equal both arms remain entirely measured (per-request variation still
flagged). Mixed/refill/open-loop counterfactuals are not inferred; raw
data remains available. Compare the median of pair-specific ratios for
ABBA/BAAB, not two independently extrapolated pooled arms.

This is an estimate of equal **total reported output** at observed mean
post-first-text rates, not literal truncation of each completion,
same-token quality, token ITL or an observed rerun. A different
completion length can change batching, attention cost, EOS, contention
and delivery; the uncertainty grows with a large length difference.
Keep raw throughput and the existing strict length guard, alongside
the normalized metric. Do not present estimates as physical speedups.
Require complete requests, usage, input identity, and matched
source/tokenizer attestation. No output normalization for refusals or
timeouts. Prefix-cache observations and optional provider snapshots stay
separate; do not infer prefill throughput solely from TTFT or memory/
active counts from requested limits.

The client tooling supports bounded text-only requests up to16,384 output
tokens,512KiB per prompt,32MiB aggregate prompts and a3600s request
deadline, with bounded SSE bytes and event counts. The existing native
wire token-observation path retains its512-token/600s bounds; use
text-only mode for longer outputs until that evidence path is extended.
These are measurement bounds, not new runtime or model capability.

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
    {"name": "In1k-Out128-c1", "workload": "/tmp/zg-workloads-c1/In1k-Out128.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/In1k-Out128.warmup.txt", "concurrency": 1},
    {"name": "In2k-Out256-c1", "workload": "/tmp/zg-workloads-c1/In2k-Out256.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/In2k-Out256.warmup.txt", "concurrency": 1},
    {"name": "In1k-Out128-c8", "workload": "/tmp/zg-workloads-c8/In1k-Out128.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/In1k-Out128.warmup.txt", "concurrency": 8},
    {"name": "In2k-Out256-c8", "workload": "/tmp/zg-workloads-c8/In2k-Out256.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/In2k-Out256.warmup.txt", "concurrency": 8}
  ]
}
```

Run with `python tools/serve-matrix.py --matrix /path/to/matrix.json --output /path/to/results.json`.
The explicit form does not expand to a compulsory concurrency campaign.
Use C1 and the actual cohort being optimized, not every width/model for
each change. Three measured requests per C1 sample and one full population
at the selected cohort are useful bounded defaults. Freeze the prepared
workload and provider settings once per comparison. Refresh optimized
vLLM at meaningful checkpoints, not after each helper.

## Selection policy (10 Dec user direction)

- **Primary objective:** everyday and substantial-context end-to-end
  performance, especially TTFT, actual output throughput and decode/ITL
  under admitted concurrency. Track actual output lengths, latency tails,
  fair refill/goodput and memory footprint; cold readiness separately.
  In32-Out8 diagnoses fixed costs; In128-Out128 exercises small requests. Neither
  establishes realistic context performance by itself. Historical 47+3
  is a correctness/dispatch witness, not an optimization objective.
- **Rapid feedback vs selection:** use the Short group whenever useful for
  quick feedback. For a material serving decision, include In1k-Out128 and/or
  In2k-Out256 that actually exercises the changed path. For a context-scaling
  change, include the relevant 8K/16K case and a smaller anchor to see the
  trend. In32k-Out512 is a regular larger-context checkpoint when admitted.
  In32k-Out1k and In64k-Out1k extend the regular Long regime;
  Extended In64k-Out16k is a periodic generation stress checkpoint after
  source/serving capacity qualification, not a per-helper requirement.
  Measure relevant long-output and mixed-arrival cells for decode/scheduler changes.
  No mandatory matrix or repeated qualification of unchanged mechanisms.
- **Accept trade-offs:** prefer no loss in any regime, but allow modest
  documented Short-group regressions for repeatable real-context gains or
  a clean, qualified foundation that enables longer-context improvement.
  Compare absolute costs and realistic use, not an equal average of tiny
  and large cells, nor an arbitrary gain floor. Choose the simplest
  beneficial scope; avoid unnecessary runtime knobs and thresholds.
  A correct architectural prerequisite may land with its enabling benefit
  stated, without claiming an unmeasured speedup.
- **Dispatch economics:** fewer physical launches/graph children, copies,
  allocations or host work are valuable signals, not proof of faster
  requests. Measure elapsed/device/host behavior with matched work,
  admitted fit and actual physical shapes. Do not conflate different
  output lengths or merely offered concurrency with completed work.
  Reopen old short-only or unexercised-shape decisions where longer work
  can amortize fixed costs or multiply repeated savings. Keep real
  measured losses tied to their scopes, don't retry superseded work.
- **Correctness unchanged:** original arithmetic and state/ownership/
  admission/completion contracts remain mandatory. Distinguish baseline
  shape/order sensitivity from candidate effects using matching actual
  ordered calls and meaningful state/operation witnesses when needed.
  vLLM compares serving economics, not universal bitwise arithmetic.

The current native Qwen source/serving ceiling is32,768 context /512
output. In32k-Out512 has been measured at C1. In32k-Out1k and both
64K input variants need X2-11 source-valid larger capacity, host/device
liveness/fit, bounded longer generation and numerical qualification.
Do not silently truncate, pad, force EOS or lift an unqualified guard
for a benchmark. Natural EOS remains mandatory: a larger output cap
and request for a longer answer do not guarantee that output length.
Measure and record actual delivered tokens. No GPU performance
workload in routine source-free checks.

See the [retrospective and retest rationale](../../.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and the [owning implementation queue](../../.agents/plans/model-execution/TODO.md).
