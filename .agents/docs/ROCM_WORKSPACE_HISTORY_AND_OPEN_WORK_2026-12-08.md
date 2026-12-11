# ZeroGravity — complete history bridge, original specifications and open-work concordance

**8 December 2026 · accepted implementation a2a0a0276fc5a44810feec39632e44ba1ed90b56**

Read with [the comprehensive provider-workspace handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md).
The preceding [resident-upload companion](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
covers the original design and all records through 3ead6187 and the
interrupted candidate. This new record closes that interruption and
extends the exact history through the completed X2-04 work. Do not
replace the linked original records with this summary. This is
navigation, not another tracker, acceptance protocol or active
performance plan. Live owning TODOs and actual source/results govern.

## A. Complete committed history and original record boundaries

All following ancestor boundaries and reachable counts revalidated on
L5 at a2a0a027. Endpoints are inclusive; after the first row the left
endpoint is excluded. The historical rewritten early graph is distinct
from this reachable ledger. No commit between these intervals is omitted.

| Ordinals | Last commit | Exact existing ledger and record |
|---:|---|---|
|1–939|05c54e5d|[OA-7D handoff](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), Appendix C (root be95424837deb7919adf34503db71d27d3ad3adb)|
|940–961|683ac065|[30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B earlier bridge|
|962–1000;1001|b262daba;f9368ec1|[29 Nov handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), Appendix B|
|1002–1022;1023|e98a6637;196f5e05|[30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B and native-transfer continuation|
|1024–1069|7318982e|[3 Dec companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md), §B|
|1070–1178|6cab5d4e|[6 Dec handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md), Appendix A|
|1179–1189|0bb9a5a7|[7 Dec companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md), Appendix A|
|1190–1202|06516294|[8 Dec prefill/submission companion](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md), §A|
|1203–1211|3ead6187|[8 Dec resident-upload companion](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md), §B|
|1212|d9ba231b83c769efeed86c4f01e191d26e6b2f77|Prior signed documentation handoff and exact recovery patch, no runtime acceptance|
|1213–1224|a2a0a027|§B of this document: all12 later commits|
|Later|Landing of this pack|Documentation only; future live source and owning plans take precedence|

For the original October design, exact recovered bytes are still available.
All five historical Git objects were checked readable during this handoff:

    git show 1b761119:.agents/plans/DECISION_REGISTER.md
    git show 1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md
    git show 7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md
    git show 7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md
    git show 7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md

Original user register U-001–070 (70 decisions), P-001–096 (96 proposals),
O-001–074 (74 questions), not 240 accepted requirements. Earlier94-source,
13-appendix and three-snapshot aggregate survives. Original rewritten
33-node graph, later129/191-source aggregates, all70 deleted reports and
exact H15 title/evidence were not recovered; retain these known limits.
17 Oct correction section explains them. Do not manufacture absent
historical details or silently promote proposals. Use exact historical
git show; no restored old files, branch, or worktree needed.

For exact source-level changes throughout the reachable record:

    git log --reverse --format='%H %s' a2a0a027
    git show <commit>
    git log --follow -- <path>

Earlier original design and decisions preserved via prior handoffs and
the full specification inventory in §E. These recover the whole surviving
record from the beginning, not just recent optimization work. Current
source and actual executed results supersede dated pending labels.

## B. Every later commit and intervening decision

At the old d9ba231b handoff, both hosts had the same uncommitted six-file
candidate. Source recovery has been completed. The following twelve
commits are the exact linear continuation; no active recovery patch
remains. Each numbered entry links to the durable quantitative baseline
and owning TODO; full implementation and document changes in git show.

### 1213 — d21c720a: wider authenticated resident upload

Completed the exact prior candidate on X2. Select8MiB direct finite/native
HIP windows with32MiB+4096 optional host allowance and original1MiB
fallback on tight/non-direct/small-chunk geometry. Dense authenticated
TensorWindow borrowed; pitched and ordinary uploads owned copies,
initialized padding. Preserve original per-transfer admission, SHA,
finite scan, physical coverage and completion ownership.
27B ABBA ready140.219→107.275s, upload94.230→61.367s, windows52,934→6,864,
same498 matrices and54,286,417,920 physical bytes. Authenticated
read68.994→44.482s; submission12.117→5.751s; barrier3.459→0.450s.
Read cost largest remaining; no independent DMA bandwidth assertion.
180 timed exact requests and four clean retirements, previous exact
27B4/4,2B10/10,0.8B10/10, both SDK profiles pass. All13 workspace
phases passed (six inherited from unchanged candidate, seven resumed).
Model-free pressure test initially failed both arms because Error::Limit
fixture stale (typed Error::Resource after e79814ce); fixed assertion,
not allocator. Healthy three geometries, exact retry/cancel/pressure,
first/last unknown cuts preserve source/transport, quarantine/event
and fence. These qualify shared owner, not new direct-path fault
injection. [Baseline](CURRENT_BASELINE.md#8-dec--x2-rocm-wider-authenticated-resident-upload).

### 1214 — 835000ce: parallel extent verification

Share already charged immutable staged bytes across scoped hash workers.
Initial width at most4 including caller, available CPU/extent count,
2MiB work per worker, admit stacks before spawn; join all and fall
back serial on typed resource refusal. Ordered whole-file SHA unchanged.
27B same-executable ABBA ready101.258→95.885s, upload57.329→51.911s,
SHA26.141→16.021s; same6,864 windows and60,866,682,656 authenticated
rounded bytes. Pooled C8 initially11.24093→10.18031 due two slow
waves; independent BA guard 320 timed exact C8 requests did not
reproduce regression (11.22440→11.23627); keep both campaigns.
All13 workspace phases, exact state/SDK, real tight serial/parallel
corruption rejection and zero charges pass. Original prior upload
ownership coverage reused; no new direct fault. Four-worker
ceiling later superseded by3415f85f, not physical saturation.
[Baseline](CURRENT_BASELINE.md#8-dec--shared-bounded-parallel-extent-verification).

### 1215 — 7dfae457: first larger-window screen and cold attribution

Important historical correction: 24MiB failed closed at first matrix
due to original32MiB conservative copy/bounce workspace cap. It was
**unmeasured/policy-blocked**, not a speed loss. 16MiB within cap
executed both ABBA orders and lost: windows6,864→3,584, bytes60.87→57.43GB,
SHA16.284→12.165s, staging4.425→10.716s, upload52.602→58.662s,
ready97.002→102.639s. 180 exact requests, four clean retirements.
No new state/final gate after rejected candidate; unchanged prior
835000ce qualification retained. Restored8MiB. Measured native
catalogue20.300s of22.141s remaining prep. Diagnostic106 modules,
18.680s HIPRTC,1.414s definition/transpile,0.230s load; 13 repeated
source hashes (3.152s redundant). Hashes alone not authorization.
24MiB was later reopened by explicit user instruction. Preserve actual
16MiB negative on old packing, not broad verdict.
[Baseline](CURRENT_BASELINE.md#8-dec--resident-window-sizing-rejected-cold-catalogue-attribution).

### 1216 — 618ed965: exact code-object reuse within one catalogue

Temporary admitted16MiB host source/code capacity within already
priced non-overlapping32MiB initialization allowance; exact generated
string equality, fixed target/options/runtime. Store only after RTC
destroy and driver module acceptance. Load each routed module
independently, original launch IO/geometry, owner and fences. No persistent
cache or compiler concurrency. Old106→93 RTC calls,13 real byte-equal
hits; catalogue20.229→17.191s, readiness96.505→92.857s.
180 timed exact ABBA, C1/C8 unchanged, original state0.8B/2B10/10,
27B4/4, both SDK and all13 gates pass. Focused vendor test run via
rustc against actual CubeCL because excluded vendored workspace test
target. No new physical unknown RTC injection. This reusable mechanism
remains selected inside serial fallback and parallel exact-source
catalogue. [Baseline](CURRENT_BASELINE.md#8-dec--bounded-exact-source-hip-catalogue-code-reuse).

### 1217 — a0f17c87: reopen bulk transfer through128MiB

User explicitly directed: do not abandon experiments at artificial
software/harness limits; ask when authorization needed; measure wider
64/128MiB where sensible. AGENTS records this. Separate ordinary
32MiB operator read/workspace from admitted bulk resident path:
logical128MiB, rounded136MiB,258 extents, conservative256MiB
copy/bounce, actual source/host charges, existing8/1 fallback,
no global increase. Actual 27B headroom1,787,100,328 bytes vs
128MiB tier536,887,296 optional allowance.

First seven-load screen (8MiB bookends, other one each, 63 timed
exact). Ready seconds:8=93.766,16=104.526,24=91.225,32=112.519,
64=112.267,128=111.527. All executed; no hidden fallback.
128 reduces windows85% and hashes but old packing dominates.
Diagnosed redundant stricter-alignment copy and whole-buffer
zeroing in CubeCL Bytes conversion; direct HIP needs raw bytes.
Second screen old8=94.247 vs single-pass24=81.954,64=96.492,
128=95.747. All36 timed exact. 24-pack leads, not selected yet
in this commit. Preserve reusable bulk mechanism and old8MiB
default; all13 gate phases (tooling separately after deadline)
and source integrity/regression pass. All99 timed requests across
eleven loads, clean retirements. No new state/SDK of combined
candidate until next commit. [Baseline](CURRENT_BASELINE.md#8-dec--reopen-bulk-resident-transfers-through-128mib).

### 1218 — 8f3242c4: select24MiB single-pass direct packing and audit

Use preferred24MiB (8/1 fallback), direct dense borrowing unchanged.
Pitched row copies once + exact zero padding, Bytes::from_elems
owned allocation instead of redundant alignment copy; ordinary
route unchanged. Copy/bounce budget unchanged, finite checks and
physical owner unchanged. Matched ABBA ready93.627→82.082s,
upload52.591→41.384s, windows6,864→2,668, rounded bytes60.87→56.47GB;
SHA16.410→11.003s, staging4.333→2.972s. 180 timed exact, four
retirements, no meaningful C1/C8 regression. Exact27B4/4,
2B/0.8B10/10 and normal/tight SDK; focused source/GPU gates, other
11 reused from precursor, no new direct unknown-cut injection.

User then requested retrospective review of all old artificial
restrictions. The [performance audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
records ten historical cases, eight opportunity families; actual
classification, candidate and explicit conditions. Audit is targeted
review of relevant records/current guards, not exhaustive rerun of
every archived campaign. [Baseline](CURRENT_BASELINE.md#8-dec--single-pass-24mib-resident-upload-and-historical-limit-audit).

### 1219 — 383530e4: user-directed X2-first revisit queue

Documentation-only. Observed X2 Ryzen AI MAX+395,16 cores/32 threads,
gfx1151 Radeon8060S driver reports96GiB VRAM, CPU-visible MemTotal
~31GiB; UMA-related figures are not independent sum. Three approved
original Qwen snapshot manifests present. X2 first for contained
screens, then deeper geometry/serving, then actual hardware/input
dependent cells. 13 X2-local items and five deferred/conditional
items. Defer only exact non-fitting or incompatible cells, not an
entire family; CUDA/NVIDIA, cross-architecture and missing input
remain separate. No new hardware, source acquisition or policy
change. User prioritized finish authentication and redundant
HIPRTC before the wider work. [Current queue](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue).

### 1220 — 3415f85f: authentication worker scaling

Real27B24MiB widths1/2/4/8/16/32, bookends and repeated best;
ready129.830/105.286/82.483/67.916/64.658/59.656s. Verified open
21.970→10.175s and staged SHA11.158→3.745s for4→32, 18 actual
shards and24/25 large-window hash workers. Separate rotating
three128MiB real authenticated spans (all32 actual) effective
SHA2.477/3.647/6.685/13.311/24.494/36.012GB/s, through current
logical CPU limit; no universal saturation. Selected32 cap/1MiB
grain, original typed buffer/stack fit and joined fallback,
no pool/dependency. 72 timed exact, eight clean retirements,
source/cache focused gates, exact states/SDK; remaining11 phases
not repeated for auth-only diff.

Actual 27B93 unique sources/code objects captured, no further
exact duplicate reuse. Explicit gfx1151 target reproduced all93
original outputs. First loader failure (Python/glibc2.42 vs ROCm
2.44) fixed with installed Nix interpreter; no compile attempted
in that failed run. Actual HIPRTC in-process widths1–32
15.396/15.441/15.593/15.582/15.728/16.128s, one CPU worth work,
RSS235→898MiB. All fit, internal serialization; measured loss
of concurrency, no general compiler implementation claim.
Independent processes2/4/8/16/32 exact93/93, wall
8.122/4.771/2.784/1.784/1.665s,16 leads practical cost/fit.
32 saves0.119s but nearly double sampled RSS (2383.9→4519.7MiB).
No production process path yet, no cold performance inferred from
compiler-only timing. [Baseline](CURRENT_BASELINE.md#8-dec--scale-independent-authentication-through-32-workers).

### 1221 — 2d778927: bounded native compiler-only processes, opt-in

Rust private entry in existing CLI, held executable registration
(not PATH/model code); library/target/include/version identity,
16x480MiB RLIMIT_AS +512MiB parent within original exclusive8GiB,
actual host admission, bounded source/code frames and all child
lifetimes joined before original actor module load. Parent-death
signal, close-range CLOEXEC, known failure fallback before load,
unknown reaping fence. No new cache or production Python.
Native standalone 16 compile93/93 exact1.848s, max VmPeak383404KiB.
Actual initial route refused due Btrfs maps device00:25 vs stat00:27
for same Nix inode; corrected to canonical mapped path/inode
and exact stamp. Old cross-binary source-map assertion invalid
against varying fresh source identities, not a compiler defect.
Corrected real27B actual16 compile+join1.859s, catalogue3.346s,
ready48.368s,18 exact short requests and clean retirement.
Serial-after catalogue17.242s, common89/93 exact, strict map
assertion stopped before serial serving. Timing screen only;
not fully matched comparison. Ordinary CLI still serial, explicit
host opt-in. Focused final build check; earlier11 phases then
timeout, final full gate pending. [Baseline](CURRENT_BASELINE.md#8-dec--bounded-native-hiprtc-subprocess-catalogue-opt-in-checkpoint).

### 1222 — 82a30a54: select native compiler workers by default

Ordinary qualified Linux HIP CLI registers held ELF, SDK opt-in,
unavailable identity/fit/registration/other backend/previous serial
keeps serial fallback. Match actual 27B ABBA ready60.904→45.986s,
catalogue17.320→3.139s, compiler15.687→1.739s, same weight inventory,
180 timed exact and four retirements, steady C1/C8 essentially unchanged.
Fresh-process varying sources: four pairs are permutations of
shared-memory slice names from upstream allocation-map iteration;
diagnostic renaming only, production compares exact bytes.
Recompile exact actual serial corpus on16 workers and exact parallel
corpus on one:93/93 each bit-identical. Kill actual owned child after
handshake; all16 joined before serial fallback, nine timed exact
requests and healthy retirement. 189 timed/234 incl warm total.
All13 final workspace phases, original27B4/4,2B/0.8B10/10,
normal/tight SDK actually parallel; no new unknown wait injection.
No further duplicate compilation work required. [Baseline](CURRENT_BASELINE.md#8-dec--select-native-hiprtc-compiler-workers).

### 1223 — 8531102e: standalone native B2, active2/3

Admit profile0/2/4/8 in HIP; auto2 for active2/3, scheduler [2,1].
Actual width-dependent native greedy arena/catalogue, roots2*active+2,
independent private state, no B3 or padding; CUDA auto/explicit0/4/8
unchanged. Actual0.8B/2B/27B state full/packet/withheld exact vs
wider controls, 27B B4 regression. 2B SDK 2/0,2/2,3/2,3/0,4/4,
offered1/2/3/6,120 timed/180 incl warm exact; C2~36→70tok/s,
C1 unchanged, actual B2 no B4/8 under smaller capacity.
Active3 offered6 53.811 vs active2 70.210tok/s: singleton survivors,
track fill/fairness X2-09. Reduced preflight model bytes by194.3MiB
(active2) and106.9MiB (active3) for2B,489.7MiB for27B active3
relative4/4; not observed memory peak. Actual CLI auto2/3 17
exact requests and real fused_cohort; initial parser expected
native_cohort, corrected shared tool and self-test. Reference HIP
0.8B width0/2 exact18-request smoke, no new oracle.
All13 gates and joined physical results. CUDA B2 standalone
pending separate qualification, no new fence injection.
[Baseline](CURRENT_BASELINE.md#8-dec--standalone-hip-two-member-cohorts-and-active23).

### 1224 — a2a0a027: provider workspace and geometry capacity

Actual1,400 provider queries, installed librocblas5.2.70204,
36 direct and22 supplied-inverse positive, all other checked9/10
statuses zero additional bytes. Keep default64MiB for current
text; actual capacity passed to original attached actor and binding
extents for GEMM, pair, direct/factor/factored solve. Factored metadata
Vec sized exact distinct planned geometries; source lease before
allocation, no hard-coded8, no in-flight growth or eviction.
Known invalid cold configuration separate from handle attach,
healthy owner remains usable, native uncertain failures fence.
Actual query direct and optional single-panel factor via original ABI
returns unavailable/None for unsupported identity/mode, never false0.
64/128/256/64MiB physical bookends,17 planned entries,14/16
prepared beyond old8. All executed cells exact, short view refusal;
unmeasured insufficient scratch cells distinct from unsupported
panel. Order64/3072 at256MiB factored6.875ms vs direct59.876ms
(two RHS, synthetic exact operands), no established improvement
from oversizing when both fit. Order128 single-panel exact, >128
requires different inverse-panel layout; direct256/768 exact at
256MiB,512/3072 query960MiB only. Current27B C8 direct24/factor12MiB;
C16=48/24,C32=96/48,C64=192/96. No new full wider-model
support proven. 32MiB model workspace possible untested whole-model
candidate, not prerequisite or selected. Early test-only error
type prevented build, corrected; early width2 runner incomplete,
corrected to full B2/B4/B8. Final128 physical6 applicable solves,
invalid cold extent refusal and subsequent healthy attach.
All10 exact state digests per model,51 SDK requests34 timed
normal/tight, all13 gate + final targeted source/GPU, clean
retirement. No new physical unknown-completion injection.
X2-04 closed, X2-05 next. [Baseline](CURRENT_BASELINE.md#8-dec--actual-rocblas-scratch-requirements-and-planned-geometry-capacity).

### Exact newer commit and path concordance

**1213 — `d21c720a8bc7ca4caf4ab94176526980598feb09`** — perf(hip): widen authenticated resident weight uploads

Changed paths (full diff: `git show d21c720a8bc7ca4caf4ab94176526980598feb09`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/CURRENT_HANDOFF.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/layout.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/qualification.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/source.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/upload.rs`
- `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`

**1214 — `835000ce06e4fca8210960dcf785ba0c5de5b68f`** — perf(artifacts): parallelize admitted extent verification

Changed paths (full diff: `git show 835000ce06e4fca8210960dcf785ba0c5de5b68f`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-artifacts/src/ssd_extent.rs`
- `crates/zerogravity-artifacts/tests/ssd_extent.rs`

**1215 — `7dfae45701def855e0b5851375dbe10dae3cd262`** — docs(perf): reject larger upload windows and attribute native compilation

Changed paths (full diff: `git show 7dfae45701def855e0b5851375dbe10dae3cd262`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`

**1216 — `618ed965c2b0da9ae9dc267568ceafb070b0b8f0`** — perf(hip): reuse exact code objects within admitted catalogues

Changed paths (full diff: `git show 618ed965c2b0da9ae9dc267568ceafb070b0b8f0`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-gpu/src/hip/native.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/context.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/context/catalogue.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/server/prepared_native.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/prepared_native.rs`

**1217 — `a0f17c875cee8fcad4bcddc6bfd4effc14123e41`** — feat(artifacts): admit larger authenticated resident transfer windows

Changed paths (full diff: `git show a0f17c875cee8fcad4bcddc6bfd4effc14123e41`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `AGENTS.md`
- `crates/zerogravity-artifacts/src/source_weights/tensor_window.rs`
- `crates/zerogravity-artifacts/src/ssd_extent.rs`
- `crates/zerogravity-artifacts/tests/ssd_extent.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/layout.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/source.rs`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/upload.rs`
- `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`

**1218 — `8f3242c40da934386a7b0b3d20f68406afd55ec4`** — perf(hip): select single-pass 24 MiB resident uploads

Changed paths (full diff: `git show 8f3242c40da934386a7b0b3d20f68406afd55ec4`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-gpu/src/resident_leases/resident_matrix/upload.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`

**1219 — `383530e47a64cfbb0d46a1e89c200522b84a8ee1`** — docs(perf): prioritize X2-ready optimization revisits

Changed paths (full diff: `git show 383530e47a64cfbb0d46a1e89c200522b84a8ee1`):

- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`

**1220 — `3415f85f62eaa435d117d7a7d589a1dd2ea34c2b`** — perf(artifacts): scale admitted source authentication workers

Changed paths (full diff: `git show 3415f85f62eaa435d117d7a7d589a1dd2ea34c2b`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-artifacts/src/ssd_extent.rs`

**1221 — `2d778927bef8df97df62b6d3a7b5eabd776ccd6d`** — feat(hip): retain bounded opt-in native RTC compiler processes

Changed paths (full diff: `git show 2d778927bef8df97df62b6d3a7b5eabd776ccd6d`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-cli/src/main.rs`
- `crates/zerogravity-gpu/src/hip/native.rs`
- `crates/zerogravity-gpu/src/lib.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip-sys/src/dynamic.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip-sys/src/lib.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/context.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/context/rtc_process.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/lib.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/prepared_native.rs`

**1222 — `82a30a540a11dbcacf554450e99d73c1df635c4e`** — perf(hip): select admitted native compiler workers by default

Changed paths (full diff: `git show 82a30a540a11dbcacf554450e99d73c1df635c4e`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-cli/src/main.rs`

**1223 — `8531102e1e72bfeada8af3da4fc1b7f4705cf0ca`** — feat(hip): admit standalone two-member text cohorts

Changed paths (full diff: `git show 8531102e1e72bfeada8af3da4fc1b7f4705cf0ca`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-cli/src/control_host/settings.rs`
- `crates/zerogravity-cli/src/serve/mod.rs`
- `crates/zerogravity-gpu/src/resident_inference/resident_text.rs`
- `crates/zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- `crates/zerogravity/src/builtins/text/qwen_source.rs`
- `crates/zerogravity/src/builtins/text/qwen_source/load.rs`
- `crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs`
- `crates/zerogravity/src/configuration.rs`
- `crates/zerogravity/tests/support/qwen_hip_population.rs`
- `tools/serve-bench.py`

**1224 — `a2a0a0276fc5a44810feec39632e44ba1ed90b56`** — feat(hip): admit planned rocBLAS workspace and geometry capacity

Changed paths (full diff: `git show a2a0a0276fc5a44810feec39632e44ba1ed90b56`):

- `.agents/docs/CURRENT_BASELINE.md`
- `.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`
- `.agents/plans/README.md`
- `.agents/plans/model-execution/TODO.md`
- `crates/zerogravity-gpu/src/hip/dense.rs`
- `crates/zerogravity-gpu/src/hip/native.rs`
- `crates/zerogravity-gpu/src/hip/qualification.rs`
- `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/server/rocblas.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/lib.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/prepared_native.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/factored.rs`
- `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/pair.rs`

## C. Historical restrictions: what to retain and what to reopen

The [complete limits audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
contains the ten cases and eight opportunity families, with source guards,
historical results, actual measurements and later updates. Read it
in full. This is an index of distinctions, not an instruction to rerun:

- 24MiB initial policy refusal superseded by actual measured selection;
  16MiB measured loss with old staging valid; 32/64/128 old and new
  packing screens genuinely executed. Revisit only with causal change.
- Width4 authentication and serial in-process HIPRTC caps are resolved
  on X2; actual independent-process win selected. CPU width32 is
  measured host endpoint, not universal throughput saturation.
- Current native C2 eligibility solved; actual C16/C32/C64 execution
  remains unimplemented/unqualified. Earlier offered16/32/64 with
  active8 never qualified physical larger cohorts. Wider provider
  workspace/table now supported for admitted operator shapes,
  single-panel >128 still implementation-blocked.
- Historical CUDA32K old capacity refusal superseded by paged/COW
  full resident execution, actual32766-token test; 600s deadline
  miss was actual workload latency, not final capacity conclusion.
  Independent populated reference/oracle separate.
- Eager CUDA split delivery initial benefit then both control and
  candidate compiler exhaustion; later fixed. Inconclusive not
  proven universal slow. Trace current host before retest.
- Graph prior full-logit route measured small gains; current
  prepared HIP active-set capture policy is untested, not a loss.
  Compact greedy graph needs genuine owner/stream/host-gap proof.
- Single-page same-stream runahead and SSD/cache-bypass measured
  regressions; actual independent multi-buffer/copy overlap
  untested; preserve shared retirement ring.
- Old X2 offline dependency, transport/heartbeat and stale-fixture
  errors prevented or interrupted execution. Superseded when
  corrected; do not repeat unless reproduced in actual current path.
- Actual row-merge relocated cyclic arithmetic mismatches and
  unequal-frontier CUDA state differences are correctness failures,
  not software-cap opportunities to ignore. Repair exact semantics.
  Prior occupancy/fused wide GDN/attention, broad two-tile prefill,
  alternate stock BF16, measured transport/cohort selectors retain
  scoped negatives. Read baseline and audit §4 before retry.
- 32K/512 output policy, source no-pad gate, projected high workers,
  capacity of real live roots/arena/opaque context, planned panel
  layouts and host/provider-dependent availability remain bounded
  by real fit and semantic support. Ask for approval before abandoning
  an untested policy-blocked cell. Never bypass actual integrity,
  completion, resource owner or trust constraints.

## D. All open lanes and owning plans

The exact [Active/Icebox/Closed index](../plans/TODO.md) is the
ownership authority. Do not derive a new delivery order from P labels.
All work items, individual tests, completed history, design and archived
negative results are in the complete owning TODOs. Read the whole owning
file, not only unchecked markers: older historical pending prose can be
superseded. The crosswalk from the preceding companion is preserved
below, with the model-execution entry and wider-provider scope updated.

| Lane | Current scope / what remains | Source of detail |
|---|---|---|
| Active P2 model-execution | X2-01/02/03/04 complete; next X2-05 resident transfer economics, then X2-06/07 wider cohorts/prefill, X2-08–13 as live queue. 27B TTFT and remaining singleton bandwidth, actual source/reference-dependent model breadth; independent CUDA27B oracle separate. Earlier root clear, singleton, cyclic decode, upload, authentication and HIPRTC selections closed. | [README](../plans/model-execution/README.md), [TODO](../plans/model-execution/TODO.md), [populated HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md) |
| Active P1 cpu-gpu-optimization | Correctness then delivered throughput. ROCm first, 27B prefill and remaining weight bandwidth, wider planned provider capacity now available for actual admitted shapes. CUDA mixed2B gate/up/vocab head cost, C1/C8 and long prompts. Vulkan actual native parity; optional compiled providers later. | [TODO](../plans/cpu-gpu-optimization/TODO.md), [backend parity](../plans/cpu-gpu-optimization/BACKEND_PARITY.md), [next performance iteration](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md), [shared memory/boundaries](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md) |
| Active P1 numerics-and-context | Independent populated full-vocab/all-domain references and exact missing input-image/large CUDA same-contract reference. Original context support is not an independent oracle. No new tolerance inferred from cross-profile NMSE. | [TODO](../plans/numerics-and-context/TODO.md), [policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), [vLLM correctness-first](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md) |
| Active P1 programmable-service | F1/F2/F3 bounded foundations accepted. PS-M client-local artifacts/import, broader typed overrides/notifications and deployment-specific OAuth/TLS; PS-C typed fan-out/join, useful authored models; K actual closed multi-op substitution; E bounded trial/lineage and guarded prepared policies; S task/RNG/input/output checkpoint/stop/restore/resume; X isolated extensions with parent-authoritative accounting. No restart of basic native attach/MCP/transfer owners. | [TODO](../plans/programmable-service/TODO.md), [README](../plans/programmable-service/README.md), [API](../plans/programmable-service/API_AND_PROTOCOLS.md), [implementation phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md), [adaptive composition](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md) |
| Active P1 serving-and-speculation | Direct paged append/attention, fair resource/admission/progress, offered concurrency1/2/3/4/8/16/32/64, actual B2 standalone now accepted on HIP, wider actual physical groups and retained speculative verification/rollback. Actual trained MiniLM, broader speech/media and non-text Realtime separate capabilities. | [TODO](../plans/serving-and-speculation/TODO.md), [README](../plans/serving-and-speculation/README.md), [OpenAI](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [batching/paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md), [fused batching](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md), [campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md) |
| Active P1 memory-and-streaming | Dynamic growth, rollback/trim, unique physical credit, real direct page consumers, bounded host/SSD tiers and live parking. Current direct bulk upload up to128MiB admitted; selected24/8/1; independent overlap remains open. Existing CUDA bounded 32K functional/paged results do not prove generic async spill/restore or independent 32K oracle. | [TODO](../plans/memory-and-streaming/TODO.md), [README](../plans/memory-and-streaming/README.md), [elastic spec](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md), [unified virtual tensors](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) |
| Active P1 pipeline-composition | Richer task DAGs, authenticated mixed-source/backend HF, region substitution/provenance, real resident cross-stage values/interoperability. Preserve native physical and source authority. | [TODO](../plans/pipeline-composition/TODO.md), [README](../plans/pipeline-composition/README.md), [shared architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md), [regions and profiles](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [profile/reuse](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md), [formats](../plans/pipeline-composition/FORMATS.md), [structure](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md) |
| Active P1 cli-device-routing | Broader catalogue/CRUD, explainable source/route selection, genuine local layer spill, explicit qualified peers/NPU, deeper observations. Separate profile selection from actual load and placement; no assumed ordinary CPU fallback for original Qwen Safetensors. | [TODO](../plans/cli-device-routing/TODO.md), [README](../plans/cli-device-routing/README.md), [CLI/UX lifecycle](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md), [mouse](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md), [live performance](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md) |
| Active P2 model-acquisition | Recursive components/release assets, verified sidecars/bundles, cloud/OCI/ModelScope/native Xet, safe reclamation and native filesystem breadth. Metadata discovery and loadability/consent separate. DeepSeek V4.1 Flash and GLM5.3 Flash metadata holds do not qualify models. | [TODO](../plans/model-acquisition/TODO.md), [README](../plans/model-acquisition/README.md), [implementation spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md), [original immutable shards](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md) |
| Active platform-and-release | Keep ten products and native CI/installers green; first public release, native filesystem breadth, Windows local import/alias/exchange/reclamation/ConPTY, signing/NOTICE/SBOM/feature isolation and secret lifecycle have own gates. Broader desktop GPU parity deferred; Linux ROCm→CUDA→Vulkan. | [TODO](../plans/platform-and-release/TODO.md), [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md), [3 Dec pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md) |
| Icebox multimodal | MM-01–24, actual trained ASR/diarization/TTS/images/video, rational clocks, cancellation/ACK/rollback, QoS. Existing bounded learned speech and translation are not all modalities. | [TODO](../plans/multimodal/TODO.md), [v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md), [v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md) |
| Icebox distributed-execution | Real authenticated peers, partition algebra, compute/state/weight/cache placement, actual transfer/admission/retirement and failure fence. Test host sync is not distributed inference. | [TODO](../plans/distributed-execution/TODO.md), [distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [remote handoff](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md), [parallelism](DISTRIBUTED_PARALLELISM.md) |
| Closed fabric-vnext-transition | S/F and bounded Q0/Q1/Q2 accepted; later expansion remains in actual owners, no migration restart. | [TODO](../plans/fabric-vnext-transition/TODO.md), [architecture](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md), [post-transition roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md), [feature parity](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md) |
| Unqueued fabric-vnext | Original design and hold, not a live resync/implementation request. | [TODO](../plans/fabric-vnext/TODO.md), [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md), [implementation/acceptance](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md) |
| Unqueued cli-ux/qwen-parity | Specs and actual option/API coverage inventories, not standalone work queues or blanket compatibility promises. | [CLI frontier](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv), [API frontier](../plans/qwen-parity/API_ROUTE_FRONTIER.csv), [CLI UX](../plans/cli-ux/) |

Historical closed labels accepted-baseline and handoff-cleanup refer to
retired graph labels, not necessarily resolvable current commits. The
previous history/open-work pack explains all closed/unqueued entries.
No global queue ownership change was made in this handoff.

For literal work-item audit at the accepted cutoff, including unchecked
markers in nested archives and non-Markdown inventories:

    git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 3ead6187 -- .agents/plans/
    git ls-tree -r --name-only 3ead6187 -- .agents/docs .agents/plans .agents/prior-art .agents/research docs

These commands expose exact text/paths, not a new list to check off.
Current TODOs outrank frozen status, and this handoff adds the pending
resident-upload item to the owning model-execution checklist.

### Ordered X2 resume and deferral

Follow the [actual host-prioritized live checklist](../plans/model-execution/TODO.md#8-dec--host-prioritized-performance-revisit-queue)
and main handoff §§7–8. X2-05 immediate, then X2-06 through13;
Host-01/02/03, Inputs-01 and Conditional-01 explicit defer/resume
conditions there. No new priority change is introduced by this
handoff. Previous audit §5 describes host feasibility; live observed
capacity/ownership outrank dated hardware inventory. Missing input
is independent of suitable host. Keep CUDA27B oracle and desktop
maintenance separate. No hardware purchase, model download, push,
public deployment or host/network/trust policy change authorized.

## E. Complete original design/specification and prior handoff inventory

The preceding companion §D and the original [30 Nov history](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
contain the detailed original document roles, chronological records
and links to earlier exact decisions. Those are part of the reading
set; do not treat this path census as a replacement. Original root
[master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md),
[traceability](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md),
[roadmap](../plans/IMPLEMENTATION_ROADMAP.md), [experiment program](../plans/EXPERIMENT_PROGRAM.md),
[integrated gates](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md),
[release gates](../plans/RELEASE_ACCEPTANCE_GATES.md) and all the
semantic, compiler, memory, backend, model, quality, execution,
scheduler, product, distributed and multimodal contracts remain
unaltered. All old user design/decision/phase records and work
items are in these tracked files or exact preserved historical
objects listed in §A.

The following census lists **every tracked** file under .agents/docs,
.agents/plans, .agents/prior-art and .agents/research at the accepted
implementation cutoff. It includes archived completed TODOs and
older handoffs/prompts, not new work to repeat. The three new handoff
files are listed at the end. File locations, not extra source hashes,
are the navigation contract. Some original source reports were
historically kept under prior-art/research; their index and original
Git object references are now also retained here under .agents/docs.

### .agents/docs — 87 tracked files

- [`.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md`](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [`.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md`](ASYNC_RESOURCE_COMMAND_IR.md)
- [`.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md`](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [`.agents/docs/COST_MODEL_AND_AUTOTUNING.md`](COST_MODEL_AND_AUTOTUNING.md)
- [`.agents/docs/CURRENT_BASELINE.md`](CURRENT_BASELINE.md)
- [`.agents/docs/CURRENT_HANDOFF.md`](CURRENT_HANDOFF.md)
- [`.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md`](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [`.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md`](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
- [`.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md`](DEVICE_KERNEL_AND_CODEGEN.md)
- [`.agents/docs/DISTRIBUTED_PARALLELISM.md`](DISTRIBUTED_PARALLELISM.md)
- [`.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md`](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [`.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md`](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [`.agents/docs/EXAMPLE_EXECUTION_TRACES.md`](EXAMPLE_EXECUTION_TRACES.md)
- [`.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md`](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [`.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md`](FORMATS_QUANTIZATION_AND_LOADING.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md`](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [`.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md`](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [`.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md`](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [`.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md`](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [`.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md`](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [`.agents/docs/MEMORY_RESIDENCY_AND_IO.md`](MEMORY_RESIDENCY_AND_IO.md)
- [`.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md`](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [`.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md`](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [`.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md`](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [`.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md`](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [`.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [`.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md`](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md`](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md`](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [`.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md`](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md`](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md`](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md`](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md`](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [`.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md`](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [`.agents/docs/OPERATOR_AND_FUSION_CATALOG.md`](OPERATOR_AND_FUSION_CATALOG.md)
- [`.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md`](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [`.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- [`.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md`](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [`.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md`](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [`.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md`](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [`.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md`](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [`.agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch`](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
- [`.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md`](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [`.agents/docs/RUNTIME_SERVING_AND_UX.md`](RUNTIME_SERVING_AND_UX.md)
- [`.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md`](RUST_WORKSPACE_AND_ENGINEERING.md)
- [`.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md`](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [`.agents/docs/SECURITY_AND_RELIABILITY.md`](SECURITY_AND_RELIABILITY.md)
- [`.agents/docs/SEMANTIC_IR_AND_COMPILER.md`](SEMANTIC_IR_AND_COMPILER.md)
- [`.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md`](STATE_CACHE_AND_TRANSACTIONS.md)
- [`.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md`](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [`.agents/docs/TERMINOLOGY.md`](TERMINOLOGY.md)
- [`.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md`](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [`.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md`](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [`.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md`](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [`.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md`](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [`.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md`](VISION_SCOPE_AND_PRINCIPLES.md)
- [`.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md`](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

### .agents/plans — 77 tracked files

- [`.agents/plans/CURRENT_STATUS_AND_TRACKING.md`](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [`.agents/plans/EXPERIMENT_PROGRAM.md`](../plans/EXPERIMENT_PROGRAM.md)
- [`.agents/plans/FULL_IMPLEMENTATION_PLAN.md`](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [`.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md`](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/IMPLEMENTATION_ROADMAP.md`](../plans/IMPLEMENTATION_ROADMAP.md)
- [`.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md`](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [`.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md`](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/README.md`](../plans/README.md)
- [`.agents/plans/RELEASE_ACCEPTANCE_GATES.md`](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [`.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md`](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [`.agents/plans/TODO.md`](../plans/TODO.md)
- [`.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md`](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [`.agents/plans/cli-device-routing/README.md`](../plans/cli-device-routing/README.md)
- [`.agents/plans/cli-device-routing/TODO.md`](../plans/cli-device-routing/TODO.md)
- [`.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md`](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [`.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md`](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [`.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md`](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [`.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md`](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [`.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md`](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [`.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md`](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [`.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md`](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [`.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md`](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [`.agents/plans/cpu-gpu-optimization/TODO.md`](../plans/cpu-gpu-optimization/TODO.md)
- [`.agents/plans/distributed-execution/TODO.md`](../plans/distributed-execution/TODO.md)
- [`.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md`](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [`.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md`](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [`.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md`](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md`](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [`.agents/plans/fabric-vnext-transition/HANDOFF.md`](../plans/fabric-vnext-transition/HANDOFF.md)
- [`.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md`](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [`.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md`](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [`.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md`](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [`.agents/plans/fabric-vnext-transition/README.md`](../plans/fabric-vnext-transition/README.md)
- [`.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md`](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [`.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md`](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [`.agents/plans/fabric-vnext-transition/TODO.md`](../plans/fabric-vnext-transition/TODO.md)
- [`.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md`](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [`.agents/plans/fabric-vnext/HANDOFF.md`](../plans/fabric-vnext/HANDOFF.md)
- [`.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md`](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md`](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [`.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md`](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [`.agents/plans/fabric-vnext/README.md`](../plans/fabric-vnext/README.md)
- [`.agents/plans/fabric-vnext/TODO.md`](../plans/fabric-vnext/TODO.md)
- [`.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md`](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [`.agents/plans/memory-and-streaming/README.md`](../plans/memory-and-streaming/README.md)
- [`.agents/plans/memory-and-streaming/TODO.md`](../plans/memory-and-streaming/TODO.md)
- [`.agents/plans/model-acquisition/README.md`](../plans/model-acquisition/README.md)
- [`.agents/plans/model-acquisition/TODO.md`](../plans/model-acquisition/TODO.md)
- [`.agents/plans/model-execution/README.md`](../plans/model-execution/README.md)
- [`.agents/plans/model-execution/TODO.md`](../plans/model-execution/TODO.md)
- [`.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md`](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [`.agents/plans/multimodal/TODO.md`](../plans/multimodal/TODO.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md`](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md`](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [`.agents/plans/numerics-and-context/TODO.md`](../plans/numerics-and-context/TODO.md)
- [`.agents/plans/pipeline-composition/FORMATS.md`](../plans/pipeline-composition/FORMATS.md)
- [`.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md`](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [`.agents/plans/pipeline-composition/README.md`](../plans/pipeline-composition/README.md)
- [`.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md`](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [`.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md`](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [`.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md`](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [`.agents/plans/pipeline-composition/TODO.md`](../plans/pipeline-composition/TODO.md)
- [`.agents/plans/platform-and-release/TODO.md`](../plans/platform-and-release/TODO.md)
- [`.agents/plans/programmable-service/API_AND_PROTOCOLS.md`](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [`.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md`](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [`.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md`](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [`.agents/plans/programmable-service/README.md`](../plans/programmable-service/README.md)
- [`.agents/plans/programmable-service/README_PROPOSAL.md`](../plans/programmable-service/README_PROPOSAL.md)
- [`.agents/plans/programmable-service/TODO.md`](../plans/programmable-service/TODO.md)
- [`.agents/plans/qwen-parity/API_ROUTE_FRONTIER.csv`](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [`.agents/plans/qwen-parity/CLI_OPTION_FRONTIER.csv`](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [`.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md`](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [`.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [`.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md`](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [`.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md`](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [`.agents/plans/serving-and-speculation/README.md`](../plans/serving-and-speculation/README.md)
- [`.agents/plans/serving-and-speculation/TODO.md`](../plans/serving-and-speculation/TODO.md)

### .agents/prior-art — 12 tracked files

- [`.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md`](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md`](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [`.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md`](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [`.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [`.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md`](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md`](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [`.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md`](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### .agents/research — 24 tracked files

- [`.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md`](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md`](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md`](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md`](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md`](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md`](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md`](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [`.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md`](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [`.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md`](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [`.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md`](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md`](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md`](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md`](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md`](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md`](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md`](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md`](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md`](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

### This handoff extension

- [FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
- [ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)

Census: 200 pre-existing tracked files in the four indicated trees; three new handoff files. The owning plans retain their current individual work items. No duplication of the full checklist or historical patches.

## F. Retained measurement and recovery locations

Durable results, positive/negative scopes, actual counts and qualifications
are in CURRENT_BASELINE and owning plans, with the detailed entries
cross-linked above. Transient binary/log/patch directories are evidence
and reproduction aids, not new release inputs, test fixtures, permanent
acceptance pins or required evidence workflow. Their existence can change;
if missing, use durable data and actual current tests, not fabricated
evidence. Prior history maps earlier runs.

| Run-local directory (L5 authored inputs; X2 execution outputs) | Purpose |
|---|---|
|tmp/zg-resident-upload-next|8MiB matched, state/SDK and original physical upload-owner probes; old recovery patch superseded|
|tmp/zg-extent-hash-next|4-worker staged SHA ABBA and independent C8 guard, exact state/SDK|
|tmp/zg-cold-window-next; tmp/zg-cold-window16-next|Initial policy-blocked24 and genuine measured16 loss|
|tmp/zg-catalogue-next|Serial compiler cost attribution106 sources, repeated hash screen|
|tmp/zg-catalogue-reuse-next|Exact-source reuse ABBA and state/SDK|
|tmp/zg-large-resident-next|8/16/24/32/64/128 sweep; old/new packing, no cap refusal|
|tmp/zg-direct-pack-next|Selected24 single-pass ABBA and physical state/SDK|
|tmp/zg-auth-workers-next|Full worker sweep, repeat, actual128MiB spans, exact captured RTC corpora and thread/process screens|
|tmp/zg-rtc-process-next|Native worker protocol, Btrfs eligibility, opt-in screen and failed cross-process source map|
|tmp/zg-rtc-select-next|Final matched ABBA, exact two-way source corpus, actual child failure/retirement, model/SDK|
|tmp/zg-cohort2-next|Native2/3/4 active-width state and SDK, HTTP Auto, source-reference smoke|
|tmp/zg-rocblas-workspace-next|1,400 query cells, wide64/128/256/64 repeat, final128 known refusal, original models and SDK|

Corresponding L5 target/*-gate.log files named in the durable baseline.
Latest gate and final affected source/GPU log are
target/rocblas-workspace-next-gate.log and
target/rocblas-workspace-next-final-gate.log.
Latest actual X2 final-run.log reports all model cross-binary exact,
normal/tight SDK replay and joined retirement. At takeover verify
actual source/owner/resource boundary; do not reapply historical
instrumentation against a changed tree or read job success as proof
all earlier cells executed. X2-05 should use current cold timings
and the existing runner, not a stale script or earlier executable.

This document is a documentation-only handoff at accepted implementation
a2a0a027. The original early design, historical unresolved gaps and all
later selected/refused/incomplete/negative decisions remain retrievable
through the exact linked records. Continue from the live source and
owning plans, not from the old handoff's unaccepted resident candidate.
