# ROCm 0.8B C8 prefill attribution — 11 December 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

## Scope and recovery

Accepted source a4f311393f8f707d07c80f35ac0ffc7821b1d63e.
No production code changed by this attribution. The interrupted prior
conversation had already completed the 2B Extended pair and accepted
80K/16K capacity. Recovered the actual X2 profiler logs and job results.
The first diagnostic build (7cc630ea-cb09-4101-9b8a-efe12da78e6a)
exited101: its extra test tried formatting ResponseEvent with Debug,
which the type does not implement. The sole patch change replaced that
formatting with an ordinary panic message. Retry
fbb14ec4-a735-4e74-8e56-f73a4a3d0710 completed exit0; both terminal and
acknowledged. See [harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md).
The source overlay was reversed before physical execution. No repeated
GPU run was necessary to recover the actual attribution.

## Actual population and provenance

Original Qwen3.5-0.8B BF16 source snapshot
d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
(repository Qwen/Qwen3.5-0.8B, revision
2fc06364715b967f1860aea9cf38778875588b17). X2 gfx1151, original native
HIP V2, admitted context18432, active/cohort8, R64 contiguous,
16GiB host/24GiB device. Actual host upper15246355264B,
model upper8343223456B, root247136256B, root reserve4448452608B,
18 roots. Original packed and cohort owners retained. Source-free
trace patch adds an ignored SDK diagnostic only, not production code.

Use the frozen medium-shared-256-v1 8192:128 population and its distinct
warmup cap8. Ordinary text streaming, no detailed token observations.
Actual input token counts:
8197,8180,8213,8251,8190,8177,8184,8188. All8 completions128 tokens,
finish length, assembled delivered text equals terminal text. All actual
input and warmup hashes independently verified against the retained
manifest, actual counts match. 1024 aggregate output,201515 native
forward dispatches. Explicit retirement: native_retired=true,
tokenizer_final_reader=true, fenced=false. Test passed1/1,114.97s
including startup and warmup. This is actual SDK attribution,
not a new clean HTTP benchmark or an ABBA selection trial.

## Timing and attribution

Wall clock uses CLOCK_MONOTONIC in the test; clip kernel and memory-copy
events to actual wave timestamps. Compute device inactivity from union
of observed device intervals, not the sum of HIP API waits. Recomputed
the existing summarizer on X2 and matched the retained attribution
byte-for-byte. Time to first nonempty text is measured in each consumer.
The first-text span ends with the first/last lane; these are prefill-
dominated windows, not exclusive prefill stages (early decode may
overlap). Trace events are not the same count as forward dispatches.

|Window|Wall s|Device interval union s|Device inactive s|Device trace events|
|---|---:|---:|---:|---:|
|Through first lane's first text|79.816413306|78.142184301|1.674229005|153354|
|Through last lane's first text|80.179774884|78.472456547|1.707318337|159446|
|Whole measured wave|87.867186573|85.570734291|2.296452282|223682|

|Kernel or family|Through last first text calls|Seconds|% wall|Whole wave calls|Seconds|
|---|---:|---:|---:|---:|---:|
|value_members_78294b31 (PV/normalization)|6162|41.893991|52.250|6906|44.654999|
|score_members_97bf6f7d (QK)|6162|28.656954|35.741|6906|29.868802|
|Other observed device operations|147122|7.924220|9.883|209870|11.049642|
|Total summed device durations|159446|78.475165|97.87|223682|85.573442|

Two member-attention kernels consume70.550945s,87.991% of the last-first
wall window (89.9% of observed summed device work). First-first window
has the same70.550945s,88.392% wall. Whole wave74.523801s,84.814% wall.
Observed inactivity only2.13% before last first text. Durations overlap
by approximately2.7ms. Other device work includes rocBLAS/Tensile,
GDN, packing, append and residuals. In the last-first window the largest
individual projection kernel is1.254839s, not a competing70s bottleneck.

Whole wave HIP API timings are inclusive, not additive wall attribution:
512 hipEventSynchronize calls74.374315s,154775 hipModuleLaunchKernel
calls5.379642s,49206 hipExtModuleLaunchKernel calls1.892519s.
The large sync duration primarily observes device work; do not
mistake it for independently removable host time. Actual device
interval union is decisive. No claim of zero host costs.

Earlier clean HTTP native/vLLM C8 8192:128:
TTFT82.186919/19.036725s, raw11.378/39.541tok/s, exact1024/1024
outputs. The traced SDK result confirms comparable scale, but it
uses different instrumentation and is not another matched HTTP arm.
Earlier16K C8 native340.057s vs37.466s vLLM; no new16K trace in this unit.

## Source localization and next implementation

Read actual code, not just kernel names:

- `zerogravity/src/builtins/text/qwen_source/load.rs`: the `long_pages`
  predicate requires supports_hip_prefill_rows(256), context>=16384
  and aligned128. The C8/R64 paged branch incorrectly shares that
  singleton-region qualification predicate. On accepted source,
  0.8B lacks R256 support and uses contiguous R64. This is a policy
  exclusion, not a measured page-fit refusal.
- `zerogravity-model-qwen35/src/plan/forward/geometry.rs`: R128
  support covers 0.8B,2B,27B; R256/R512/R1024 only2B.
- `zerogravity-gpu/src/resident_program/text_execution/cohort/attention.rs`
  invokes `rows::members::launch_active_members` on contiguous
  cohorts. `source_attention/rows/members.rs` chooses row tiles
  within actual score/binding/grid limits. Each tile invokes the
  generic member score/value kernels in `rows/member_kernels.rs`;
  candidate views end at the actual frontier, not padded capacity.
- Direct compact paged path lives in
  `resident_inference/paged_state/direct_hip.rs` and
  `source_attention/rows/members.rs::launch_paged_members`, with
  original packed ordered kernels in `hip/ordered_attention.{rs,hip}`,
  `hip/packed_pv.hip`, shared geometry in `source_attention/rows.rs`.
  Native grouped geometries (8Q/2KV and24Q/4KV) and prepared
  availability are distinct from the source selector.

First qualify independent same-R64 0.8B C8 direct paging at the
existing context/host/device envelope, retain original cold fallback
and source arithmetic. Compare actual full state, logits, withheld
and terminal partial rows, next decode, real serving and ordered
calls. Do not force wider singleton/projection geometry or unmeasured
automatic paging at other widths. Preserve the earlier rejected
grouped R4/R2 and neutral actor/table results; this is a distinct
consumer with a genuinely different measured residual.

During this documentation recovery another execution lane began
that exact experiment (see [harness note](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md)).
Its independently authored L5 patches and running X2 comparison
are not part of the accepted a4f31139 result. Revalidate the actual
owner, state, admission, and terminal results before repeating or
integrating. Do not claim a new serving speedup from this profile.

## Evidence

[Archived exact diagnostic recipes and small result records](rocm-extended-prefill-2026-12-11/README.md);
X2 `tmp/zg-08-prefill-attribution-20261211/actual/`:
run.log, trace_kernel_trace.csv (98,196,620B),
trace_hip_api_trace.csv (53,926,521B), trace_memory_copy_trace.csv,
trace_agent_info.csv. Parent attribution.txt and profile-retry.log.
Raw traces remain host-local; do not delete during handoff. Original
prepared prompts and warmup in
`tmp/zg-refresh-20261211/numeric-medium/`.
The current shared benchmark and earlier actual results are in
[the numeric baseline](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md).

## Later candidate qualification

The separate lane completed the scoped R64 paging state/logit
witness and native ABBA. See the [later recovery snapshot](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md).
At 07:07 UTC the remaining gate was portable-release and tooling,
not another profile or model run. Revalidate acceptance before
continuing. These measurements are not part of the preceding
contiguous profiler trace.
