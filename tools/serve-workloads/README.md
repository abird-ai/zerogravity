# Realistic serving workload profiles

The old 47-input/3-output integer-continuation prompt remains a historical
exact-dispatch and correctness witness, not a current performance gate.
**Optimize for real workloads, not tiny-request scores.** Numeric workload
labels are rendered-input target : output cap. Ordinary groups follow input
length; both64K-input variants are Extended. Default preparation remains
1024:128 and2048:256. There are thirteen profiles.

|Group|Label|Input target|Output cap|Context incl. headroom*|
|---|---|---:|---:|---:|
|Short|32:8|32|8|1,024|
|Short|128:128|128|128|1,024|
|Medium|1024:128|1,024|128|2,048|
|Medium|1024:256|1,024|256|2,048|
|Medium|2048:128|2,048|128|3,072|
|Medium|2048:256|2,048|256|3,072|
|Medium|8192:128|8,192|128|9,216|
|Medium|8192:256|8,192|256|9,216|
|Long|16384:256|16,384|256|18,432|
|Long|30720:512|30,720|512|32,768|
|Long|30720:1024|30,720|1,024|33,792|
|Extended|61440:1024|61,440|1,024|65,536|
|Extended|61440:16384|61,440|16,384|80,896|

*Includes the natural input tolerance (5%, at least two tokens), rounded
up to1024 tokens. This is a workload bound, not provider eligibility or
physical memory. Numeric labels use exact input targets, including the
previous nominal32K/64K labels'30720/61440 headroom. The manifest records
actual input tokens, actual required extent, group, prompt family, portable
file stem and hashes. Display labels contain a colon; filenames and wire
request IDs use the corresponding hyphenated stem (1024-128.json).
The CLI also accepts historical micro/short/everyday/standard/extended/
long/long32/long64 and In...-Out... aliases. These are input aliases, not
a promise to reproduce a superseded prompt family. Older raw results
retain their original bytes, labels, source identities and caps. A cap
override is a different workload (e.g.2048:64, not2048:256).

### Medium crossed input/output family

The six Medium cells share one task style (about150 words) and one
natural source start per lane across all three input lengths. At a fixed
input length, the128/256 output caps use byte-identical pre-rendered
prompts and a byte-identical distinct warmup. Across input lengths,
the excerpts are nested, without repeated filler or mid-sentence
truncation. The family is generated consistently even when only one
cell is requested. A fixed input / variable output comparison changes
only the cap; a fixed output / variable input comparison varies the
source extent with matched task and source start. Record actual EOS
and lengths; an output cap is not a forced completion length.

The new manifest family `medium-shared-256-v1` intentionally changes
the old1K/128 and2K/256 prompt populations. Their earlier measurements
remain useful historical baselines but must not be relabeled as this
family. The8K/256 population matches its prior prompt hashes for the
tested eight-request corpus; reuse only where actual hashes, source,
cap, configuration and warmup match. All other existing profile prompt
and warmup bytes remain unchanged at the same preparation population.

### Corpus and longer cases

The32:8 questions diagnose fixed overhead. Other prompts use natural
sentence/paragraph excerpts from the frozen engineering packet
(`docs/WHITEPAPER.md` and `docs/ENGINEERING_SPECIFICATION.md` at
`db3106d6`). The30720/61440 input variants append the existing
`engineering-long.md` supplement, eleven local design documents at
the same cutoff. It is supplied as quoted document content, not new
runtime instructions. No external downloads or generated filler.
30720:512 and30720:1024 request about300/600 words with natural EOS;
they are a progression of intended answer length, not a same-prompt
cap-only experiment. 61440:1024 requests about600 words;
61440:16384 requests a substantial multi-section review (about9600
words), without forced output or repetition. Use a different local
corpus via `--corpus` if appropriate. Corpus/tokenizer and warmup/
measured prompt identities remain explicit.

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
  --output /tmp/zg-workloads-rapid --requests 3 --profiles 32:8 128:128
# Medium crossed grid (select useful cells, not a compulsory matrix):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-extended --requests 3 --profiles 1024:128 1024:256 2048:128 2048:256 8192:128 8192:256
# Large-context checkpoints (larger routes need qualification):
python tools/serve-workloads.py --tokenizer /absolute/original/model/files \
  --output /tmp/zg-workloads-large --requests 8 --profiles 30720:512 30720:1024 61440:1024 61440:16384
```

Each profile writes standard `workload.v1` JSON and a distinct unmeasured
warmup prompt. Retain the generated directory and manifest with the comparison
results. Actual token counts include the original chat template; accept
approximately ±5% (at least two tokens for 32:8), not synthetic exact padding.
The Qwen3.5 template is rendered with `enable_thinking=False`, including its
empty thinking block. For another model inspect the actual rendered template;
not all templates honor that parameter. Tokenizer files, corpus, and measured
prompt digests are recorded. Both servers receive the **same pre-rendered
raw completions prompt**, without applying chat framing again.

## Compare

Use the original weights and tokenizer, same physical device, BF16,
equivalent active/concurrency/context bounds and optimized provider settings.
Context must accommodate the longest actual input plus its output cap
(e.g. 18,432 for 16384:256). Verify actual admission; a policy refusal
is not a speed result. For the primary uncached profile disable prefix reuse
where supported (vLLM `--no-enable-prefix-caching`; ZeroGravity
`--no-prefix-cache --prefix-cache-entries 0` on native HIP). Use distinct warmup/measurement prompts
and the same greedy temperature 0/top_p 1/n 1 for both. Natural EOS is allowed.

```sh
python tools/serve-compare.py \
  --zg-model source --vllm-model source \
  --zg-endpoint http://127.0.0.1:8000 --vllm-endpoint http://127.0.0.1:8001 \
  --request-kind completions --comparison-mode realistic --closed-loop-workload \
  --workload /tmp/zg-workloads-c1/1024-128.json \
  --warmup-prompt-file /tmp/zg-workloads-c1/1024-128.warmup.txt \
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
repetition 2 includes the reverse order. Warmups default to the first
request's output cap. For long runs under a process deadline, use e.g.
`--warmup-max-tokens 8` to shorten only the unmeasured request on **both**
providers. This must be positive and cannot exceed that first cap. Reports
record the warmup cap separately; a short warmup may leave more JIT work
in the measured wave. `cold_process` has no warmup and rejects the flag.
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
    {"name": "1024-128-c1", "workload": "/tmp/zg-workloads-c1/1024-128.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/1024-128.warmup.txt", "concurrency": 1},
    {"name": "2048-256-c1", "workload": "/tmp/zg-workloads-c1/2048-256.json",
      "warmup_prompt": "/tmp/zg-workloads-c1/2048-256.warmup.txt", "concurrency": 1},
    {"name": "1024-128-c8", "workload": "/tmp/zg-workloads-c8/1024-128.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/1024-128.warmup.txt", "concurrency": 8},
    {"name": "2048-256-c8", "workload": "/tmp/zg-workloads-c8/2048-256.json",
      "warmup_prompt": "/tmp/zg-workloads-c8/2048-256.warmup.txt", "concurrency": 8}
  ]
}
```

Run with `python tools/serve-matrix.py --matrix /path/to/matrix.json --output /path/to/results.json`.
The explicit form does not expand to a compulsory concurrency campaign.
Use C1 and the actual cohort being optimized, not every width/model for
each change. Three measured requests per C1 sample and one full population
at the selected cohort are useful bounded defaults. Freeze the prepared
workload and provider settings once per comparison. For C1/C8 scaling
comparisons prepare the same eight-request population once and use the
explicit first-three subset for C1 or all eight for C8. Separately
preparing three versus eight requests can change source anchors. These are
sampling instructions for the benchmark phase, not per-helper gates.

## Selection policy (10–11 Dec user direction)

**Final objective (29 Dec):** implement and qualify the full
[Qwen matrix](../../.agents/plans/model-execution/TODO.md#qwen-execution-matrix)
before benchmarking. Then beat the [matched upstream](../../.agents/plans/FULL_IMPLEMENTATION_PLAN.md#qwen-cpu-and-rocm-performance-target)
for every prompt size and concurrency. The 13 profiles and C1/C8 are
anchors, not the boundary. Include intermediate, mixed and larger valid
lengths and every width through saturation, including uneven groups.
Match actual source, arithmetic, tokenization, hardware and budgets.
Private CPU GGUF results are not ROCm comparisons. Keep unsupported
cells open.
Lower TTFT and generation cost, higher equal-output throughput;
measure actual and estimated work separately. Temporary scoped trade-offs
remain permissible during implementation, but losing and unmeasured
cells remain explicit open work. No averaged parity claim, no arbitrary
minimum gain, and no compulsory all-profile run for every helper.

- **Primary objective:** everyday and substantial-context end-to-end
  performance, especially TTFT, actual output throughput and decode/ITL
  under admitted concurrency. Track actual output lengths, latency tails,
  fair refill/goodput and memory footprint; cold readiness separately.
  32:8 diagnoses fixed costs; 128:128 exercises small requests. Neither
  establishes realistic context performance by itself. Historical 47+3
  is a correctness/dispatch witness, not an optimization objective.
- **Rapid feedback vs selection:** use the Short group whenever useful for
  quick feedback. Medium is the primary crossed input/output regime;
  compare same-input cap pairs and same-cap input scales when useful.
  TTFT can dominate Short. For a context-scaling
  change, include the relevant 8K/16K case and a smaller anchor to see the
  trend. 30720:512 is a regular larger-context checkpoint when admitted.
  30720:1024 extends the Long regime. Both61440 cases belong to
  Extended; use them at larger context/generation checkpoints after
  source/serving capacity qualification, not for every helper.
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

Native original ROCm source accepts an explicit host allowance with
`--host-mib 20480` (typed `serve.host_mib`) for larger admitted
plans. Default16GiB; explicit larger caps are checked against the
observed host ceiling and original process arbiter. This is a
reservation ceiling, not physical usage or guaranteed fit. The
0.8B C1 61440:1024 contiguous pair completed with this20GiB cap.
Other original-source arithmetic/backend overrides remain refused.

The current native HIP V2 Qwen source/serving ceiling is81,920
context /16,384 ordinary text output; detailed per-token observations
remain512. Other numerical/source routes retain their32K limits.
Actual selected source/physical plan still decides fit.
Oversized observation requests refuse before admission rather than
truncate. Use text-only mode above512; background replay prices actual
requested event slots and retains finite byte quotas. Existing wire
budget remains1MiB per connection, so generation eligibility does not
guarantee arbitrary serialized output fits. The server-owned response
lifetime defaults to180 seconds and
can be explicitly configured from1 to3600 seconds using
`--response-timeout-secs` or typed `response_timeout_secs` settings.
SDK builders expose `response_timeout(Duration)`. Both previously
timed-out native cells (0.8B C8 16384:256 and2B C8 30720:512)
completed with540 seconds; no model capacity or arithmetic changed.
30720:1024 fits the current context on the prepared corpus and has
actual small-model C1 physical execution. The first2B C1
61440:1024 pair completed at65536/24GiB/16GiB with exact1024
outputs on both providers. Other models, wider cohorts and
larger output extents still require actual source/physical fit
and numerical qualification. The2B C1 61440:16384 native arm completed5446 tokens at natural
EOS with cap16384, context81920/24GiB/20GiB host, explicit
`--response-mib 16` and finite lifetime. Full physical16384-token
model output and retained background replay remain unqualified.
Do not silently truncate, pad, force EOS or lift an unqualified guard
for a benchmark. Natural EOS remains mandatory: a larger output cap
and request for a longer answer do not guarantee that output length.
Measure and record actual delivered tokens. No GPU performance
workload in routine source-free checks.

See the [retrospective and retest rationale](../../.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
and the [owning implementation queue](../../.agents/plans/model-execution/TODO.md).
