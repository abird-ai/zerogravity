# Retained Long attention experiments — historical, not selected

These are exact L5-authored run-local source patches and reproduction recipes
from the 10 Dec work. The original control runtime is db77d1d8; 5a34f8d8
records rejection of both grouped/PV experiments. Do not apply these patches
to the current checkout or treat them as accepted selectors. Review actual
live source, ancestry, authorization, and a meaningful changed hypothesis
before reusing a primitive. See
[complete new history](../../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-rocm-direct-paged-history-and-open-work-2026-12-10-md)
and [current baseline](../../../../docs/CURRENT_BASELINE.md).

|Archived file|Original L5 path / base|Purpose|
|---|---|---|
|[Interrupted PV](interrupted-pv.patch)|tmp/zg-grouped-long/interrupted-pv.patch / db77d1d8|Recovered eight-file QK hoist and temporal PV prototype; not a selected runtime.|
|[R4 combined](grouped-pv-r4.patch)|tmp/zg-grouped-long/candidate.patch / db77d1d8|Bounded member groups, page hoist, 4-row PV; Long regression and unresolved HTTP differences.|
|[R2 combined](grouped-pv-r2.patch)|tmp/zg-grouped-long/r2/candidate.patch / db77d1d8|2-row PV alternative; Long near-flat negative, unresolved HTTP differences.|
|[Broad prefill](broad-paged-prefill.patch)|tmp/zg-prompt-lifetime/prefill.patch / 5a3f1bbc|Unrestricted grouped lowering before preferred-tile scope; rejected at Long. The narrowed version is already committed in db77d1d8.|
|[Fixed-shape C8 Long oracle](fixed-shape-c8-long-witness.patch)|tmp/zg-grouped-long/witness.patch / db77d1d8|Reuse the existing aligned prefill test with the real Long corpus, fixed 250×64+17, all eight members, withheld and following full-logit decode; all48 matched for both candidates. Diagnostic only.|
|[Original replay](replay.sh.txt), [benchmark](bench.py.txt)|tmp/zg-grouped-long/{replay.sh,bench.py}|Historical A/B recipe; exact HEAD/overlay assumptions and runtime closure paths need reconciliation before reuse.|
|[R2 replay](replay-r2.sh.txt), [benchmark](bench-r2.py.txt)|tmp/zg-grouped-long/r2/{replay.sh,bench.py}|Historical reversed BA recipe; same cautions.|

The isolated [QK page/writer patch](qk-page-writer.patch) was subsequently
selected after repeatable C1/C8 Long improvements, extended medium checks
and exact ordered-call qualification; see the [follow-up](../ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md#user-follow-up-compound-long-wins-extended-workload-qualification).
Do not reapply the archived patch to the current selected source.

The original raw receipts, logs, cached model data and retained native binaries
remain on L5/X2 under the paths in CURRENT_BASELINE; they are not duplicated
into Git. No requirement to keep every generated artifact or build another
evidence harness. The durable source archive preserves the reusable technical
work and original negative selection decisions.
