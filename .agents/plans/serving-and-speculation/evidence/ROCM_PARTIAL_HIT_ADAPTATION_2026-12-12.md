# Canonical partial-hit adaptation — 12 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Previous canonical compatibility fallback9bca78e2 qualified by
9c08ab50 (all13 workspace phases, actual 8K churn/edit and listener).
Kernel optimization remains parked at6a0bf4eb. No new arithmetic,
allocator, authority, eviction policy or index.

## Candidate

Use the existing compatible exact semantic lookup and existing
common-prefix hint even when lookup returns an earlier complete
root. The aligned hint must be >=1024, strictly greater than that
root's frontier, and strictly before the ordinary last state-only
prompt checkpoint. If the already restored frontier reaches the
ordinary checkpoint, skip the hint scan. All original Reference64
geometry checks, spare three-entry/two-context-weight headroom,
duplicate/pressure checks and original committed publication remain.
A hint grants no restore right. Learn only when a request actually
computes that full64 state-only frontier; private decode roots stay
ineligible. Preserve stock/default and all other providers.

Tested X2 parent9bca78e2 overlay
a6d9cadd03ab5c23aedb058ca679715232ea9045c529360afe884b3e89261376;
CLI551226c08965c27deb67d54168a75916552076dd8924965a96bc63d21afe8815,
lib test cd7119cf926138070d6d8a12144ec9edc98950fca8fa43efaf41488e7481ed8f.
Source-only change qwen_source/execute.rs. L5 parent9c08ab50 differs
from X2 parent by test assertion/docs only; initial L5 source gate
refused rustfmt layout. Formatted patch
9c5c2d06ca4d24c7f8b37f3d3262e80f741a5c1d472836c77142ecbc58daf163;
reconstructed whole source compared equal except whitespace.
No physical candidate binary was claimed freshly rebuilt after formatting.

## Generated sibling workload

Original BF16 0.8B/2B, X2 native HIP V2, admitted Reference64
R64/page128, context18432, active/cohort8, 24GiB device/16GiB host,
8-entry LRU. Frozen original8177 prompt, actual first response128 IDs
and three distinct rendered followup questions, final repeat.
Exact original tokenizer, output text SHA and prompt hashes; no forced
generation. Both measured model histories have earlier8128 and
useful target8256. Candidate does not learn on first partial hit with
no later divergent compatible history; second sibling computes and
retains8256. Third sibling restores it. Control9bca78e2 restores8128
on all three; both repeat8320.

|Model|Third sibling fresh/previous/candidate TTFT ms|Executed steps fresh/previous/candidate|
|---|---|---|
|0.8B|3089.11/116.58/63.07|42132/9428/9300|
|2B|5436.08/180.28/90.51|42132/9428/9300|

All20 paired enabled/control-vs-disabled outputs exact prompt hashes,
IDs/text/usage/finish/wire and actual model-step accounting;30
measured requests/six graceful HTTP lifetimes (warmups excluded).
Previous entries2/3/4/5/5, candidate2/3/5/6/6 including warmup.
Additional128 replay tokens avoided for the third sibling only.
No unconditional retention or background work. Each arm exactly
retires sampled272351232B, KFD0/busy0. Single observations, not
latency distributions or vLLM comparisons.

## Evidence

L5/X2 tmp/zg-partial-hit-20261212: candidate.patch, formatted.patch
(L5), history.py, measure.py, private.sh, build-run.sh,
measure-run.sh, lifetime-run.sh; generated-run.log and
results/generated/*/results.json with original receipts.
L5 full-gate.log first formatting refusal, formatted-gate.log
for recovered assembled validation. Long hierarchical edit results
and physical lifetime checks below when completed. No broad
provider/27B/Extended or archival completion claim.

## Long hierarchical edited history and checkpoint

2B original BF16 16384:256, same admitted Reference64 geometry,
8 entries. Early edit learns7808; later edit restores7808 and
candidate learns14016. Distinct later sibling restores14016 vs
previous7808; ordinary repeat16384 on both. Later sibling TTFT
fresh12362.19/previous7517.82/candidate2335.99ms. Executed steps
fresh82543/previous50543/candidate44335, saving6208 vs previous.
All10 candidate/control-vs-fresh responses exact. Fresh arm first
three requests completed; fourth timed out at the campaign's
remaining-time limit (12.325s), no completed response. Recovered
only last two in a new disabled listener, same prompt hashes,
IDs/text/usage/finish. Original failed arm retired; recovery
retired272351232B, KFD0/busy0. Logs long-run.log/recover-long.log,
results/layered and recovered-results/layered. Long timings are
single observations; no complete all-grid parity claim.

All13 formatted L5 workspace phases passed (terminal exit0);
original formatting-only failure retained. Combined partial-hit
campaign30/30 paired exact, 45 completed measured requests
(excludes warmups and incomplete attempt). All owned jobs terminated
and acknowledged. New candidate's physical one-entry/lifetime
checks were scheduled after Long but not reached following fresh
control deadline. Repeat these and tight4/unrelated/churn guards
before broader stage3 acceptance. Previous fallback lifetime
qualification remains accepted. No new provider authorization,
kernel work or push. X2 remains at clean9bca78e2; next sync by
verified local bundle. Earlier full historical reading remains
incomplete as recorded in the prior compatibility report.
