# Realistic serving workload profiles

The old 47-input/3-output integer-continuation prompt remains a historical
exact-dispatch and correctness witness, not a current performance gate.
**Optimize for real workloads, not Micro/Short scores.** Default corpus
preparation is Everyday and Standard; all eight profiles are available.
Micro and Short are explicit, cheap diagnostic/rapid-iteration profiles.
Extended fills the 2K–16K gap with an 8K context case.

| Profile | Input tokens (rendered target) | Output cap |
|---|---:|---:|
| micro | 32 | 8 |
| short | 128 | 128 |
| everyday | 1,024 | 128 |
| standard | 2,048 | 256 |
| extended | 8,192 | 256 |
| long | 16,384 | 256 |
| long32 | 30,720 | 512 |
| long64 | 61,440 | 1,024 |

The micro questions are concise natural-language tasks. Other profiles use
different natural sentence/paragraph excerpts from the frozen engineering
review packet, with a brief explanatory or analytical task. The packet
contains the project's own `docs/WHITEPAPER.md` and
`docs/ENGINEERING_SPECIFICATION.md` as of `db3106d6`, not new runtime
instructions, model-generated filler, duplicated random token sequences,
or external downloads. It is supplied as document content to the model.
Generated prompts have distinct task/excerpt pairs, not necessarily disjoint
documents. Long32 and Long64 append the frozen `engineering-long.md`
supplement to that original corpus: eleven additional architecture, compiler,
memory, state, device, scheduler, numerics, cost and distributed-execution
documents from `.agents/docs` at the same `db3106d6` cutoff (trailing
line whitespace removed). No change
to the original six profiles' prompts or corpus. Longer tasks request about
300 and 600 words respectively. Each profile records its actual corpus hash;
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
  --output /tmp/zg-workloads-rapid --requests 3 --profiles micro short
# Context-scaling checkpoint (select useful cells, not a compulsory matrix):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-extended --requests 3 --profiles everyday standard extended long
# Large-context checkpoints (Long64 requires a qualified larger route):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-large --requests 8 --profiles long32 long64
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
  --workload /tmp/zg-workloads-c1/everyday.json \
  --warmup-prompt-file /tmp/zg-workloads-c1/everyday.warmup.txt \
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
    {"name": "everyday-c1", "workload": "/tmp/zg-workloads-c1/everyday.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/everyday.warmup.txt", "concurrency": 1},
    {"name": "standard-c1", "workload": "/tmp/zg-workloads-c1/standard.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/standard.warmup.txt", "concurrency": 1},
    {"name": "everyday-c8", "workload": "/tmp/zg-workloads-c8/everyday.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/everyday.warmup.txt", "concurrency": 8},
    {"name": "standard-c8", "workload": "/tmp/zg-workloads-c8/standard.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/standard.warmup.txt", "concurrency": 8}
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
  Micro diagnoses fixed costs; Short exercises small requests. Neither
  establishes realistic context performance by itself. Historical 47+3
  is a correctness/dispatch witness, not an optimization objective.
- **Rapid feedback vs selection:** use Micro/Short whenever useful for
  quick feedback. For a material serving decision, include Everyday and/or
  Standard that actually exercises the changed path. For a context-scaling
  change, include the relevant 8K/16K case and a smaller anchor to see the
  trend. Long32 is a regular larger-context checkpoint when admitted.
  Long64 (and beyond) is a periodic scaling/stress checkpoint after actual
  source/serving capacity qualification; not a per-helper requirement. Measure
  relevant long-output and mixed-arrival cells for decode/scheduler changes.
  No mandatory matrix or repeated qualification of unchanged mechanisms.
- **Accept trade-offs:** prefer no loss in any regime, but allow modest
  documented Micro/Short regressions for repeatable real-context gains or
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

The Extended profile uses the same original natural-text corpus and fits
the 18,432-token configured capacity when input+output actually fit.
Long32 and Long64 name **total context budgets**, not exact input lengths:
30,720 + 5% tolerance + 512 = 32,768, and
61,440 + 5% tolerance + 1,024 = 65,536. Always check actual rendered
input and output cap before admission, for warmup and measured requests.
The current Qwen source/serving ceiling is 32,768 context / 512 output.
Long32 is eligible for physical fit checks at 32,768; Long64 cannot
execute on that native route yet. X2-11 owns the source-valid capacity
extension, host/device liveness/fit, longer generation and numerical
qualification; corpus preparation is not execution support. Do not silently
truncate, pad, force EOS or lift a guard for a benchmark. Keep natural
EOS and record actual generation lengths, since increasing an output cap
does not guarantee more output. No GPU workload in routine source-free checks.

See the [retrospective and retest rationale](../../.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and the [owning implementation queue](../../.agents/plans/model-execution/TODO.md).
