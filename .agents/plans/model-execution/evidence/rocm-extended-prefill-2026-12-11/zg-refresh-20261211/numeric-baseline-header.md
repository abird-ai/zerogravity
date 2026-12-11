# 11 Dec — numeric workload baseline and crossed Medium grid

Selected inference runtime `9de02c4e3cb7d890d54ec8299cdaeb36bb8e624f`.
No inference source changes. Benchmark tooling checkpoints `7bccce41`
(equal-output normalization and bounded long-output client) and
`1997e925` (numeric labels and crossed Medium family).
Earlier [11 Dec baseline](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
remains the record of the original six-profile campaign and first
actual30,714-input/512-cap pair. This continuation reuses only actual
verified identical cells; original prompt families stay distinct.

## Current workload family

Numeric display labels are input target:output cap, with no nominal
K ambiguity. Portable file stems/IDs use hyphens, old aliases accepted.
Short diagnoses fixed costs; Medium is the primary input/output
separation regime; Long tracks scaling; both64K variants are Extended.
No extra32K/2K-output tier. Natural EOS, no repeated padding/filler,
source-bound tokenizer, frozen original raw completion prompts.

|Group|Label|Prepared max input+cap|Conservative context bound|
|---|---|---:|---:|
|Short|32:8|40|1024|
|Short|128:128|261|1024|
|Medium|1024:128|1172|2048|
|Medium|1024:256|1300|2048|
|Medium|2048:128|2191|3072|
|Medium|2048:256|2319|3072|
|Medium|8192:128|8379|9216|
|Medium|8192:256|8507|9216|
|Long|16384:256|16661|18432|
|Long|30720:512|31320|32768|
|Long|30720:1024|31832|33792|
|Extended|61440:1024|62507|65536|
|Extended|61440:16384|77839|80896|

Actual original tokenizer validation all13,8 distinct measured requests
and1 warmup each. New `medium-shared-256-v1` generates the three input
sizes together using the same150-word task and source start, nested
natural excerpts. At each input size the128/256 cap variants have
byte-identical prompts/warmup. All9 input triples (including warmup)
verified nested. Actual 1024 inputs1033,1044,1029,1026,1005,1022,1028,1029;
2048 inputs2063,2046,2046,2040,2053,2049,2017,2053;
8192 inputs8197,8180,8213,8251,8190,8177,8184,8188.
Both original small models share tokenizer files; independently
rendered27B Medium also has identical prompt bytes, counts and warmup
but its tokenizer identity is separately verified. New1024/2048
prompt populations differ from old engineering-v1. Retained8192:256
matches its actual prior prompt and warmup bytes; non-medium existing
populations unchanged. Do not rename historical1K/2K as new family.
Actual caps are part of labels, including historical27B1024:64/2048:64.
Long30720:1024 answer instruction differs from30720:512; this is
not a fixed-prompt cap-only A/B.

## Method and normalized comparison

Same cached BF16 sources, X2 gfx1151, native ROCm7.2.4, retained
optimized vLLM0.33.0 ROCm7.2; serial owned providers in the mandatory
private-network harness, verified original sources, original tokenizer,
no prefix reuse, greedy raw completions. Small-model context18432,
24GiB budget, C1 three distinct requests, C8 one eight-request wave;
larger cells context32768 and indicated populations. Warmups are
distinct capped8. Actual27B context2560/75GiB (or explicit separately
admitted alternatives). Canonical Medium cap128/256.
The new small-model Medium runs cover five fresh cells each; the
8192:256 cell is reused only after actual per-request prompt hash,
input count, cap and family verification. This is a baseline
checkpoint, not a repeated controlled runtime-optimization A/B.

For an actual matched pair of completed populations, common output
S=min(actual totals). Preserve shorter measured arm entirely, including
offered window and rate. For longer L, scale only each post-first-text
service duration by (S-n)/(L-n), n=request count; preserve TTFT, client
backlog and dispatch offsets. C1 subtract summed saved service time
from original offered window. Single-wave C8 subtract changed last
completion, not summed overlapping savings. Both arms remain measured
when totals equal. This estimates equal-total work, not identical
per-request truncation, exact token generation or true token ITL;
content, contention, scheduling, EOS and delivery may differ. Require
complete actual input/usage and source/tokenizer match. Withhold on
incomplete cells, missing timing or unmodeled refill/open-loop
schedules. Retain raw per-request length guard and actual measurements
even when the guard fails. No normalization of timeout cells.
Post-first ms/token is median of (service elapsed - service TTFT) /
(actual output -1) for each actual request, not provider physical ITL.
For fixed-input/variable-output studies inspect actual delivered
length and post-first time; fixed-output/variable-input inspect
TTFT and generation cost versus context at the same cap. Do not
pretend cap equals actual output. Short may be dominated by TTFT.

Source-free bench, comparator, owned lifecycle and matrix tests pass
for normalization/client-cap checkpoint. Actual tokenizer tests
qualify final numeric grouping and prompt family. No new inference
runtime gate needed for tooling-only changes; the selected runtime's
prior all13 gate remains applicable to its unchanged source.
