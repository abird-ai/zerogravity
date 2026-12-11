# Plans

**Current delivery priority:** shared foundations accepted on their qualified paths. Focus on **Linux x86-64: ROCm, CUDA, then Vulkan**. Keep Windows and macOS builds, dependency isolation, installers and existing native smoke tests green; defer desktop feature parity. See the [delivery order](FULL_IMPLEMENTATION_PLAN.md#delivery-order).

This folder is the agent planning entry point. Start here, then work from
`TODO.md`. Git is the authoritative history (author, time, diff, provenance sha);
this folder keeps the live queue and per-plan checklists.

Current source, tests, and TODO.md are authoritative. Git retains retired history; deleted takeover snapshots are not live instructions.

New agent: [11 Dec comprehensive handoff — native 80K/16K, real-workload comparison and 0.8B prefill attribution](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md) · [starting prompt](../docs/NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md) · [complete history and record concordance](../docs/ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md).
Historical recovery runtime a4f31139; the scoped 0.8B C8 paging candidate was subsequently accepted at b3b6e196 (all13 phases), and 963def6c records the selected 0.8B and 27B C8 reprofiles plus lifecycle preflight cleanup. Both checkpoints synchronized to X2. Revalidate actual HEAD and ownership; do not repeat completed checks. See the live baseline and owning TODO for the next explicit 27B C8 paging qualification. [Harness recovery and cleanup](../docs/HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md).

Historical 10 Dec flight-boundary entrypoint (preserved context):
New agent: [10 Dec comprehensive handoff — real workloads, flight boundaries and workspace retention](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md) · [starting prompt](../docs/NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md) · [complete history and record concordance](../docs/ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md).
Handoff runtime 418f49f7; 11 Dec continuation selects the generic aligned packed-paged QK writer (C8 Extended/Long +1.35/+2.30% rate, -1.35/-2.42% TTFT, all13 gate phases, 48/48 state and 760/760 ordered calls exact; see current baseline). Prior scoped QK/R512/GDN and flight proof/access/ledger/retained scratch remain selected. Interrupted retention recovered, all13 phases and original state/ordered-call/tight-fit checks pass. X2-07/08/09 active: actual residual private candidates and exact attention/projection, then remaining roadmap. Last authorized upstream fa45f8cf. [11 Dec fresh vLLM comparison](../docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md) at runtime9de02c4e, Long32/Long64 benchmark extension and first Long32 C1 matched measurement. See incomplete cells; no new runtime optimization, push or host/model authorization.
[Numeric continuation](../docs/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md): all24 small-model crossed Medium cells complete; equal-output estimates and actual deadline blockers. Subsequent finite lifetime and independent1024-token text generation recover both previous native deadline cells and both small-model C1 30720:1024 pairs; historical27B C8 cap64 peers recovered. Context32768/observation512 limits remain.
See [current baseline](../docs/CURRENT_BASELINE.md) and [live queue](model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).

Historical 10 Dec direct-paged entrypoint (superseded continuation):
New agent: [10 Dec comprehensive handoff — direct paged KV and Long recovery](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md) · [starting prompt](../docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md) · [complete new history and preserved-record concordance](../docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md).
Accepted runtime db77d1d8; 5a34f8d8 records rejected grouped Long PV variants and recovery of the remaining four workspace phases. Direct compact paging, scoped C1/C8 selection, batched append/decode, tokenizer scratch lifetime and scoped whole-tile prefill landed. X2-07 active: profile actual accepted C8 Long and optimize the largest measured residual; both R4/R2 variants rejected despite exact fixed-shape state, with unresolved HTTP differences. No new vLLM comparison or host/model authorization.
See [current baseline](../docs/CURRENT_BASELINE.md) and [live queue](model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).

Historical 9 Dec entrypoint (superseded continuation, preserved record):
Preceding handoff: [9 Dec comprehensive handoff — compact KV and certified zero suffix](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md) · [starting prompt](../docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md) · [complete new history and preserved-record concordance](../docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md).
Accepted runtime35c8d9d6, recovered interrupted zero-suffix phase complete.
L5/X2 synchronized; actual state/ragged/Long-to-Short/27B witnesses,
source/GPU gates and all88 timed requests exact. Original2B C1 Long6.593s,
0.8B6.411s; historical vLLM5.292/4.338s, not a new comparator.
Compact BF16 KV saves900/900/650MiB at actual measured contexts.
X2-07 remains active: next direct compact page-aware append/attention,
then exact tiled attention, independent GDN preparation and shape-stable
refill; no capacity-wide gather/scatter bridge or duplicate KV cache.
See [current baseline](../docs/CURRENT_BASELINE.md) and [live queue](model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).
The [packed-attention predecessor](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md),
[admitted-prefill handoff](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
and [earlier complete history](../docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
remain integral history; their recovery instructions are superseded.
The full historical chain and original design/specification/decision map
are in the new master and companion. All existing owning plans remain.


Earlier measured progression (individual historical scopes, not new
matched results or current next-step instructions):
The resident-upload phase is selected: 27B matched readiness
140.219→107.275s, upload94.230→61.367s, exact state and SDK replay,
all13 production workspace phases. Earlier selected source authentication
60.547→22.744s. Fresh matched 2B C1/C8 native/vLLM43.079/48.879
and231.492/234.209 tok/s; 27B3.326/3.799 and11.164/13.316.
[Measured baseline](../docs/CURRENT_BASELINE.md).
Parallel extent verification selected: SHA26.141→16.021s,
upload57.329→51.911s, readiness101.258→95.885s; exact state/SDK
and all13 phases pass. Separate C8 guard11.224→11.236 tok/s.
Earlier16MiB lost;24MiB was refused, not measured. Reopened below. Native catalogue
compilation accounts for20.3s of22.1s other cold prep (106 modules,
18.68s HIPRTC,13 repeated source hashes/3.15s repeat work).
Exact-source bounded catalogue reuse selected:106 modules,RTC106→93,
catalogue20.229→17.191s, readiness96.505→92.857s; all13 phases and
physical state/SDK replay exact.
Bulk transfer mechanism through128MiB verified; all six sizes
physically tested, no global limit change. Single-pass24MiB matched
27B ABBA readiness93.627→82.082s, upload52.591→41.384s, windows
6,864→2,668; all180 timed requests exact, four clean retirements.
Selected preferred24MiB with8/1 fallback; source/GPU phases and
exact27B/2B/0.8B state/SDK replay pass. Full13-phase gate belongs
to the immediate bulk-transfer precursor.
[Historical refusal and opportunity audit](../docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
distinguishes untested policy-blocked cells, incomplete execution,
measured losses and actual correctness failures.
**Next — X2 first:** follow the [host-prioritized revisit queue](model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).
Authentication worker scaling selected:32 ceiling/1MiB grain,
27B readiness82.483→59.656s, actual32-wide staged SHA36.0GB/s,
exact state/SDK. HIPRTC exact-source reuse13/106 already selected;
remaining93 sources/code objects unique. All1–32 in-process threads
serialize; separate16 processes compile all93 exact objects in1.784s
vs15.396s serial (32 gives1.665s at much higher memory).
Native independent compiler workers now selected: actual27B ABBA
readiness60.904→45.986s, catalogue17.320→3.139s, all180 timed
requests exact; same-input CLI corpora93/93 each, actual child
failure fallback and all13 final workspace phases, exact state/SDK.
Default qualified Linux HIP CLI registration; SDK opt-in.
Standalone native max-width2 and active2/3 selected on X2:
2B C2~36→70tok/s, C1 unchanged, exact0.8B/2B/27B state,
SDK independent roots/refill and ordinary CLI Auto2/3. Reference
HIP width2 smoke exact; CUDA0/4/8 unchanged.
X2-04 qualified: actual rocBLAS scratch queries, variable admitted
workspace64/128/256MiB and planned geometry capacity beyond8; exact
operator results and model state/SDK replay. Current64MiB model default
unchanged. X2-05 completed: packed finite validation, dense direct
eligibility, retired staging and bounded host overlap, 16/24/32/64/128MiB
actual screen, selected24MiB+adjacent authenticated boundary reuse.
See [current baseline](../docs/CURRENT_BASELINE.md).
X2-06 actual explicit C16/32/64 decode exact across original
0.8B/2B/27B; Auto stays <=8. Existing packed-prefill serial/packed
scope exact on2B C32/C64 and27B C32. **Next:** remaining X2-07
wider prefill/cohort eligibility and long stage/scratch economics, then
compact graphs, mixed arrivals, independent streaming and actual
context/output capacity.
Real-context performance policy (10–11 Dec): numeric input:cap labels,
Short32:8/128:128, Medium1024/2048/8192 x128/256,
Long16384:256/30720:512/30720:1024, Extended61440:1024/
61440:16384. Medium shared-prompt crossed grid isolates cap effects
and varies nested excerpt length at a fixed cap. New1K/2K prompt
family supersedes old populations for new comparisons; old results
remain historical, 8K/256 same bytes. Optimize primarily Medium/
Long and admitted larger contexts, Short rapid diagnostics;47+3
historical exact witness. Default1024:128/2048:256. Actual
input+output fit and provider limits mandatory. Raw and paired
equal-total-output estimates retain one real arm and actual TTFT.
Use relevant cells rather than compulsory matrix; accept modest
Short trade-offs for verified real-context gains. Keep original
correctness/ownership/admission requirements.
11 Dec user goal: beat optimized vLLM for original0.8B/2B/27B
across every one of the13 profiles, C1 and C8 (then qualified wider
cohorts), on TTFT, equal-output throughput and generation cost.
Temporary trade-offs are progress, not final parity. X2-11 bounded
lifetime/capacity first, then severe0.8B C8 prefill,27B,2B remaining
attention/projection/flight costs and shared scheduling. Never hide
unmeasured or losing cells in aggregate results.
See [workload policy](../../tools/serve-workloads/README.md) and
[historical retest review](../docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md).
Initial2B smoke was
~76%/~75% of vLLM; corrected C1/C32 ABBA (pre-R128) Micro C1
90.68%, Short C1 85.10%, Micro C32 46.61%, Short C32 ratio withheld.
Selected R128 Long native TTFT50.978→44.867s, no fresh matched
vLLM arm; earlier vLLM5.380s gap remains substantial.
See [workload usage](../../tools/serve-workloads/README.md). Defer only hardware-dependent cells and
missing-input scopes, with explicit resume conditions. All recovered
opportunities remain open; measured losers are conditional revisits,
not blanket retries. No artificial policy refusal counts as a loss.
The earlier admitted-prefill handoff started from ed7d4854; the packed-QK
recovery at6ca3a65d/45f7933e and zero-suffix recovery are now closed.
Accepted QK-only runtime5bc2cb8a is followed by shared GDN lane
tiling1d552119 and refined direct-paged singleton R512 in CURRENT_BASELINE.
Verify actual HEAD; do not reapply older recovery overlays.
The [preceding 8 Dec](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md),
[7 Dec](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
and [6 Dec](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
packs preserve earlier original design, decisions and historical evidence.

Repository naming follows the short canonical vocabulary in
[TERMINOLOGY.md](../docs/TERMINOLOGY.md). New code must name the engineering
concept rather than historical qualification shorthand.

For accepted desktop scope, see the [platform checklist](platform-and-release/TODO.md).
The earlier desktop work is documented in the [3 Dec comprehensive desktop portability/release handoff](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md),
[exact continuation history and current open-work companion](../docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
and [next-agent prompt](../docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md).
The recovered APFS/acquisition implementation at 7318982e is intact;
the exact-source Mac builds and isolated affected regressions passed.
The older [CURRENT_HANDOFF](../docs/CURRENT_HANDOFF.md) is preserved.
The prior [30 Nov native-transfer recovery handoff](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md),
[complete history/open-work companion](../docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
and [next-agent prompt](../docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md) cover
accepted F1/F2/F3, MCP/native attachment, attached Web and signed transfer controls
at 196f5e05, with the original historical/design map and all owning open work.
Read that prior main body for the original foundation and attachment contracts, after the new main handoff. The [29 Nov pack](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
retains the exact foundation and operational MCP history. Broader TUI attachment and serialized UI attach-or-embed subsequently landed; see the live programmable-service checklist.
The historical [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
§§0–13 and Appendix F preserve original architecture, chronology, accepted
work and the recovered OA-7E work. The
[OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
User-priority [UX-11 A/B/C/D presentation, diagnostics and source-aware launch](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) accepted at 683ac065: actual native Nix package, physical L5 launch and joined retirement, complete assembled gate 2620/0/112 (327 Rust suites). The normal dependency acquisition policy is in AGENTS.md. The bounded programmable-stack PS-F1/F2/F3 common foundation is now accepted; [its owning checklist](programmable-service/TODO.md) records exact native scope and reused evidence. Preserve existing backend evidence and proceed with ready independent backend, adapter and capability lanes.
Prior unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--amd-parity) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
P3A ordinary cold cohort/exact device envelope and comparator usage
completeness implemented at 50f6e276; X2 exact commit sync and locked
offline Cargo restore complete. Full gate 2,603/0/112 (326 suites,
519s) and real 0.8B/2B C1/C8, 27B C1 native public cells pass;
explicit sequential control passed. Pinned vLLM restored and rooted;
all three original models C1/C8 optimized HTTP, 81/81 exact requests
and physical retirement pass. P3B compact feedback and P3C exact RMS
row regions/flattened GDN gate physically validated. Fresh paired
0.8B/2B C1/C8 before region optimization; native A/B 47+3/16 gains
up to 20%. Fresh 27B C8 pair at 54b2c910, 5.8652/13.51425 tok/s,
32 exact timed requests and joined retirement. The fresh 27B C1
pair also completed (2.25575/3.82090 tok/s); initial C1/C8 coverage
complete, not full numerical/state or SLO parity. Assembled gate
completed at UX-11D closeout. Next measured temporal/recurrent and
attention regions remain in their existing backend lane after the
shared programmable-stack foundation exit.
OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
cold endpoint markers/help, documented actual supported routes and
capability limits, and focused-qualified safe error/refusal behavior.
SDK audit: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s). Assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
Ordinary public benchmark: actual CPU Qwen0.8B canonical listener,
all three routes exact native output/usage/finish,16/16 and native
peak2; source-free benchmark/comparator/lifecycle/matrix pass.
Final 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed. Next ordered ROCm on X2.
OA-6 trained MiniLM, OA-7 synthesis/streaming and OA-8 image generation
require actual authorized source and capability acceptance. No new model download.
OA-4 fully accepted after the serial resident lifecycle retry; OA-5
focused/SDK/assembled qualified. Deeper M2 inspection stays optional and
capability-bound. §10.2 records remaining packaging and physical
qualification caveats (old P4B blockers resolved).
Appendices A–E preserve the engineering index, unresolved checklist,
complete reachable Git ledger, every post-M1 landing and plan delta,
and the complete previous main body. The retained
[UX-P-M1 pack](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md),
[UX-9B pack](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md),
[Phase 1 exit pack](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md),
[25 Nov foundations](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
and [24 Nov foundations](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
link the original October design, exact chronology and accepted/rejected
experiments. Old prompts are historical. Read the new main body first,
then relevant appendices. The [full ordered plan](FULL_IMPLEMENTATION_PLAN.md),
live source, executed tests and owning TODOs remain authoritative.
The handoff is a requested navigation snapshot, not a separate tracking system.

## Layout

```text
.agents/plans/
  README.md                 overview + spec
  TODO.md                   queue: Active / Icebox / Closed
  <plan>/README.md          plan details + author/co-authors
  <plan>/TODO.md            Base + Committed + Uncommitted + Tests
  <plan>/HISTORY.md         optional chronology (heavy plans)
  archive/<year>-Q<n>.md    quarterly rollup of closed plans
```

Plans are directories, flat under this folder; do not nest plans. One plan per
effort; split into sibling plans only when a design is too large for one TODO.

## Queue — `TODO.md`

One line per plan:

```markdown
## Active
- [~] P0 <plan> — @owner — <one-line> — [details](<plan>/README.md)

## Icebox
- [ ] <plan> — [details](<plan>/README.md)

## Closed
- [x] <plan> — <closing-sha> — <date>
```

- Active is sorted P0 → P2; moving a plan from Icebox to Active is the act of
  prioritising it.
- `[ ]` open · `[~]` active · `[x]` done · `[!]` blocked.
- P0 requires human promotion and a named incident coordinator.

## Plan — `README.md`

Open with the plan's authorship and ownership:

```markdown
Author: <user>
Co-authors: <comma-separated AI models used>
Owner: @<user|agent>
```

Then what the plan is and why it exists, plus **Design**, **Decisions** and
**References** sections as needed. Split a section into `DESIGN.md`,
`DECISIONS.md` or `REFERENCES.md` only when it grows large, and link back.

## Plan — `TODO.md`

```markdown
# <plan>

Base: `<sha>`

## Committed
### `<sha>` — <what this set landed>
- [x] <item>

## Uncommitted
- [ ] <item>
- [ ] <item> — <blocker/reason>

## Tests and verification
- [x] <test or gate> — `<sha>`
- [ ] <test or gate>
```

- `Base:` is the commit the plan started from.
- Completed work is grouped under the commit that landed it; append new groups.
- Tests are a flat list; tick each with the sha when the commit's provenance
  group is added.
- A plan is done when `## Uncommitted` is empty and every test is `[x]`.

## History — optional `HISTORY.md`

For heavy or multi-agent plans, keep an append-only chronology:

```markdown
- 2026-10-18 09:14 — @owner — opened; claimed P2
- 2026-10-18 09:40 — abc1234 — implemented parser; tests pass
- 2026-10-18 10:02 — @reviewer — reviewed; requested X
```

Light plans can skip it; the commits are the history.

## Parallel work

`main` is the only persistent checkout and branch. On l5, do not create additional
Git worktrees for normal implementation, profiling or review: the canonical
`target/` and `tmp/` trees are very large and must not be duplicated. Parallel
agents may inspect the same checkout or use bounded ephemeral external scratch,
but durable repository checkouts/branches are not coordination state. Reconcile
finished work into main, remove temporary `_tmp` runners/isolated build output
when done, commit logical units, and keep transient logs/artifacts out of tracked
documentation unless they become stable fixtures.

## Closeout

All tests `[x]` and `## Uncommitted` empty → move the queue line to `## Closed`
with the closing sha and date. Quarterly, roll older `## Closed` entries into
`archive/<year>-Q<n>.md` and prune their plan directories; git retains them.
