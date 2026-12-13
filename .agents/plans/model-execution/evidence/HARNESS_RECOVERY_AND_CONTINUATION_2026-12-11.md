# Interrupted Extended/profile campaign — recovery and harness cleanup

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

11 Dec 2026, p/abird/zerogravity. This record separates actual build,
execution and cleanup failures from a conversation/tool interruption.
It does not diagnose an inaccessible conversation-runtime stack.

## Verified recovery

At 06:43–06:44 UTC, both existing main checkouts HEAD
a4f311393f8f707d07c80f35ac0ffc7821b1d63e. X2 clean; GPU busy0,
VRAM274448384B, no KFD owners. L5 had only the four prior comparison
documentation changes and unrelated docs/DEVELOPMENT.md and four Nix
files. Index clean. The signed runtime's ED25519 signature is good;
allowed-signers file absent, no principal matched. Do not change trust.
L5 origin/main then d75eedd69bdcef7bbe09f673b2a44a06be28407a,
X2 tracking ref older; do not infer upstream permission or fetch/push
to align those refs. Both actual accepted HEADs matched.

The prior comparison was not an unfinished GPU task. Recovered actual
native and vLLM samples, input/prompt/cap identities, natural stop
terminals, pair normalization and both clean provider shutdowns.
Native job b05c6b1e-77dc-4354-afeb-b17abfe5c3be and vLLM
dc1ab85b-71db-48af-a973-33084dd8b9d3 terminal exit0, spools
acknowledged. Full capacity gate complete across original11 plus
recovered2. No need reapply the 80K overlay or repeat that comparison.

The subsequent 0.8B SDK trace also completed. First job
7cc630ea-cb09-4101-9b8a-efe12da78e6a exit101; retry
fbb14ec4-a735-4e74-8e56-f73a4a3d0710 exit0, both already
acknowledged when queried. Actual full trace and terminal result
survive. Recomputed summary matched byte-for-byte; verified original
prompt/warmup hashes and actual counts. See
[actual prefill attribution](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md).
No owned execution work was restarted during this recovery.

## What went wrong (separate incidents)

|Failure|Evidence and consequence|Resolution/disposition|
|---|---|---|
|Diagnostic build failure|First profile.log reports Cargo exit101. Diff of profile-original.patch/profile.patch changes only unexpected ResponseEvent Debug formatting. ResponseEvent has no Debug implementation in router/dispatch.rs.|Use ordinary error message or explicit matching, not a production trait addition for a diagnostic. Retry actually passed. Original compiler JSON was overwritten by successful retry; do not invent an exact diagnostic code or message.|
|Wrong runner filename|Extended record.md: job782f67e3-6829-4a9e-b8d0-9bb5a4a9d5eb exited1 before provider launch. Candidate binary/launcher filename mismatch.|L5 corrected runner; both actual providers later completed. No model failure, no partial performance datum.|
|Strict lifecycle schema|Explicit-host first run put host_mib at the top level rather than nested resource_limits; exited before provider launch.|Correct nested field, validate declaration before spawning. Actual 0.8B matched Extended passed.|
|Outer gate deadline|80K assembled job58912d0e-55d6-4b4a-9bd0-170104ec65f6 passed11 phases before timeout. Recovered portable-release/tooling via 5fecb1ce-ad3f-4b65-a4d0-bc10a05c20d8.|All13 passed on unchanged crate bytes; no failing test asserted. Similar earlier 1K-output and deadline-limited campaigns are explicitly recorded in their records.|
|Connector cleanup verdict|The retained Extended record says the bundle tool reported tree leftovers despite successful Git operation. The exact original bridge response is no longer retained in the acknowledged spool; independently checked both HEADs and clean X2.|A cleanup verdict is not the same as a source/operation verdict. Verify processes and Git operation independently. Never blindly retry fetch/merge or claim success solely from exit0; inspect actual cleanup before new work. No remaining process was found for that earlier operation at recovery.|
|Missing Python PATH / postprocessing|Initial 11 Dec Extended trace summarization lacked Python on PATH; existing pinned interpreter resolved it.|Use declared shell/runtime path for postprocessing; replay the analyzer against retained trace, not GPU work.|

The prior assistant turn stopped after recovering the pair and tracing
the 0.8B wave. There is no retained evidence that the inference process
crashed or that the tool-session interruption originated in a specific
connector component. Job elapsed counters on repeated reads need not
be treated as physical runtime; use recorded measurement windows and
terminal receipts. The exact cause of the conversation stopping is
unknown. Do not conflate wrapper failures with runtime correctness.

## Cleanup work for the next phase

Keep this with the existing benchmark/lifecycle owners; reuse
`tools/serve-lifecycle.py`, `tools/serve-bench.py`,
`tools/serve-compare.py`, `tools/serve-matrix.py`,
`scripts/check.sh` and the connector job interface. Do not build a
new general job manager or mandatory evidence ceremony.

- [ ] Consolidate small repeated launch/build/overlay helpers where
  useful. Validate expected executable path, manifest and lifecycle
  resource-limits schema before provider launch; separate immutable
  fixture identity from cap/label aliases. Fail early with a clear
  phase and preserve original error output.
- [ ] Persist actual phase boundaries and terminal results in the
  existing run log; separate compile, cold readiness/warmup,
  measured request window, graceful retirement and cleanup.
  Recover by known job ID; if creation response lost, inspect recent
  jobs and exact run paths before relaunch. Record the actual returned
  job ID immediately. A terminal/acked job can have missing spool;
  retained run-local files are the recovery source.
- [ ] Use connector-native bounded timeout, not nested process-group
  escaping timeout/job control. Keep child work in the owned group,
  trap and reverse only owned overlays, join worker/provider children,
  verify shutdown/closed endpoints and actual GPU owners. A bridge
  tree:leftovers verdict needs explicit inspection; never kill
  unrelated jobs. If process cleanup cannot be proved, record
  uncertainty and do not start overlapping physical work.
- [ ] Budget cold load plus warmup plus expected actual generation
  plus cleanup, separately from finite server response lifetime,
  HTTP client deadline and outer campaign limit. The bridge shell
  job ceiling is1500s; avoid a monolithic native+vLLM+full-gate
  invocation. For full-cap sustained generation split provider arms
  into independently recoverable bounded jobs with identical frozen
  inputs. A longer deadline or cap is eligibility, not speed.
  Use check.sh --list-phases / --phase for legitimate recovery of
  unfinished phases on identical source. Revalidate changed scope,
  not every completed physical case. Do not shorten requested cap,
  pad output, force EOS or bypass private-network isolation.
- [ ] Retain original failure logs (or a concise original diagnostic)
  when retrying; use separate attempt paths, not overwriting the only
  failed Cargo JSON or raw sample. Keep verified results distinct from
  partial, unrun, refused and timed-out cells. For report-only failure,
  re-run the read-only analyzer, not inference.
- [ ] Improve the trace test's unexpected-event diagnostic through
  the existing typed event cases. Keep it test-only, use meaningful
  state/ownership witnesses, no blanket Debug derive or per-helper
  fixture explosion. Check actual provider arithmetic/fit rather
  than rely on name/hash alone.
- [ ] Explicitly record owner and active GPU/build slot before
  changing source or starting a physical run. A session ID alone
  does not transfer ownership. Do not end a turn with an unsupervised
  job that this invocation started. If another agent is working,
  do not acknowledge, cancel, merge or take credit for its job.

## Concurrent activity discovered during handoff

At 06:48:35 UTC, new L5-authored `paging.patch`, `witness.patch`,
`qualify-paging.sh`, `bench.py` and `bench.sh` appeared under
`tmp/zg-08-prefill-attribution-20261211/`. X2 GPU became occupied.
These were not launched by the recovery/documentation invocation.
At 06:51 L5 showed new uncommitted changes to forward/geometry.rs,
qwen_source/load.rs and load/ragged_decode_tests.rs. Preserve them.
At 06:52:42 X2 retained `qualify-paging.log`: actual same-R64
contiguous and paged 0.8B C8 differential passed, frontiers
4096/8128/8177/8178,8 lanes; printed durations88.75585806 /
19.796014176s for its diagnostic scopes. `abba.log` and
`A0-08-ctx18432-a8-zerogravity/` appeared, GPU still busy.
These are a separate in-flight experiment and not a new accepted
serving speedup. Recover its actual terminal status, source,
state/ordered outputs, all arms and gate from the original owner
before deciding selection. Do not rerun it simply because this
handoff does not claim its final result.

The recovery invocation started no GPU/model/compiler job, only
read-only report reconstruction. It has no active owned jobs.
The other lane can advance HEAD legitimately. Treat the timestamped
observations here as historical, and inspect actual checkouts/jobs
at the next takeover. No push, trust or OS policy change authorized.

## Concurrent 0.8B C8 paging candidate — later recovery snapshot (07:07 UTC)

The separate lane completed the scoped candidate and retired its jobs.
It is **not yet an accepted runtime commit** at this snapshot.
The full state differential covered eight real 8177-token prefixes
(127×64 + 49), all 42 domains and terminal/following logits at
4096/8128/8177/8178, withheld prefill/decode binding and state.
R64/C8/context18432/page128, host16GiB/device24GiB. Contiguous
model/host upper bounds8343223456/15246355264B, paged
8343241888/14644775744B. Diagnostic scoped durations88.75585806/
19.796014176s, total test125.92s. Both owners retired; physical job
`bf95c40a-daab-4983-82d1-376969183077` exit0/ack.

The four-arm native HTTP ABBA used the same real prompts and cap,
ordinary text, R64/C8/context18432, lifetime540s, actual admission
assertions. 128/128 requests, all four receipts clean. Medians:

| Numeric workload | Contiguous TTFT s | Paged TTFT s | Contiguous raw tok/s | Paged raw tok/s | Equal-output B/A pair ratios |
|---|---:|---:|---:|---:|---:|
|1024:128|2.063559|1.215684|181.4889|230.92055|1.2466 / 1.3006|
|2048:256|6.159451|2.472053|111.1532|170.12685|1.5167 / 1.5446|
|8192:128|81.113591|14.985153|11.41105|54.5727|4.6927 / 4.8144|
|8192:256|81.489514|14.751628|18.60925|73.91095|3.8861 / 4.1062|

Some concurrent output lengths/text differ; preserve actual lengths
and samples, same-call physical exactness, and separate arithmetic
witness. Do not assert identical whole-request output or infer a cause.
The 8K:128 TTFT reduction is ~81.5%; raw throughput ratio ~4.78x.
Comparison with previous matched vLLM is historical, not a new paired
vLLM run. The 8-request wire probe also completed, all eight
provider-bound complete IDs,1005 output, actual paged producer
observation support None; separate from ordinary text ABBA.
All five lifetimes clean; X2 clean and idle after retirement.

Retained exact candidate patch SHA256
`75322ac7cfa67ee219ff41a462ae080e232bd55986058d620262ba24a6a8d268`.
L5 assembled job `eca35407-88bf-4eb0-a45e-7a966e8e344e`
timed out after11 passed phases; portable-release incomplete,
tooling unrun, no observed failed phase. Do not redo completed
physical, ABBA or wire cases. After checking actual HEAD and other
ownership, recover the two remaining phases on unchanged source;
only then sign the accepted checkpoint and sync X2, if still
pending. If already accepted, continue from that descendant.
The original owner selected the candidate for gains pending this gate.

Evidence: L5 `tmp/zg-08-prefill-attribution-20261211/record.md`,
`selected-candidate.patch`, `assembled.log`; X2 matching run directory,
`qualify-paging.log`, `abba.log`, `comparison-final.txt`,
`matrix.jsonl` and provider receipts. ABBA job
`f22f981c-0104-4a8b-babe-021aff628848`, wire job
`88f57fa7-172e-4f5f-96f7-a558383d288d` completed exit0/ack.
All jobs of that lane reported retired/acknowledged. This recovery
did not launch or claim those measurements. The actual accepted HEAD
and live plans always override the timestamped snapshot.


## Completed continuation (07:43 UTC)

The pending paging candidate was accepted in signed b3b6e196; all13
phases passed, recovering only portable-release and tooling on the exact
previously qualified crate bytes. Signed 963def6c adds lifecycle executable
preflight and nested resource-limit diagnostics; 15 lifecycle tests and
the comparator, lifecycle and matrix self-tests passed in the mandatory
private-network harness. Both actual SDK traces (selected0.8B 8192:128
and original27B 2048:64 C8) completed and retired. See
[the live baseline](PERFORMANCE_HISTORY.md#11-dec--selected-08b-and-27b-c8-physical-reprofiling)
and owning TODO. Both main checkouts synchronized, X2 clean and idle;
bundle connector cleanup verdicts independently rechecked. No trust change.
The earlier snapshot is historical, not an instruction to repeat completed
work. Remaining harness consolidation and exhaustive historical reading
remain open; do not claim completion from a document inventory.
