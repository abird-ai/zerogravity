# Performance limits and untested opportunities — 8 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Scope: targeted retrospective on the live model-execution, CPU/GPU optimization,
memory/streaming and serving/speculation plans; CURRENT_BASELINE, the December
ROCm history packs, relevant historical Git decisions, and current source
guards. Source cutoff a0f17c87, plus the selected direct-packing qualification.
Search of 160 plan/doc Markdown files found 79 files containing refusal/untested/
execution-boundary terms. This is a priority audit, not a claim of line-by-line
requalification of every archived campaign. Keep old executed results intact.

User direction: investigate authorized increases of software limits, rather
than close an optimization because an old harness/eligibility ceiling refused
it. If approval is needed, ask before abandoning it. Actual memory fit, exact
source/math, ownership, cancellation, completion and unknown-state fences
remain requirements. Never bypass them to obtain a number.

## 1. Classify outcomes on independent axes

- **Untested / policy-blocked:** stopped before relevant work because of a
  software limit, selector, profile or withheld benchmark. No speed conclusion.
- **Incomplete / infrastructure-blocked:** build/loader/cache/connector failure,
  interruption, missing reference, or incomplete response. Keep partial data
  and distinguish a completed deadline miss from a run never started.
- **Measured deadline miss:** actual workload exceeded the declared deadline;
  valid latency/SLO failure, not a measured eventual completion time or proof
  that a different resource policy cannot win.
- **Measured loss / neutral / inconclusive:** name actual kernel, model,
  hardware, workload, resource policy, comparator and timing scope. A broad
  selector losing at C8 does not negate a measured C1 gain or a dormant
  primitive on another shape. Order-sensitive noise is inconclusive.
- **Correctness/ownership failure:** actual mismatch, unsafe lifetime or
  unknown device state. Fix the underlying contract before selection; never
  reclassify these as harmless test caps.
- **Qualified selection:** relevant correctness, actual serving benefit,
  retirement and admission. A diagnostic timing screen can precede unrelated
  whole-workspace gates; it is not production acceptance.

## 2. Historical reclassification and supersession

| Record | What actually happened | Current disposition |
|---|---|---|
| 7dfae457, larger resident upload | 24MiB refused on first matrix by 32MiB copy/bounce workspace cap; 16MiB completed both A/B orders and lost | 24 was untested, not a performance loss. a0f17c87 reopened both limits and all six sizes through128MiB completed; new packing changes the economics. |
| 28 Oct CUDA2B32K fit, then e8c36fb7 | Old resident inventory refused; later streamed load admitted. 600s response deadline reproducibly missed; partial residency/16MiB serial page did not cross deadline | Old capacity assertion was false after d16f096. Obsolete scratch removed (138,428,516B) and paged COW made full weights resident. Actual 32766-token paged run passed224.80s; same-capacity1024 prompt283.22→28.56s. Superseded admission blocker, not a current 32K capability refusal. Independent populated numerical oracle still separate. |
| ca6e99f9 / d68b6490, 27B X2 host/load | External process disappearance before inference; later one source-host run with external2s heartbeat passed75.20s unchanged. R9/R10 HTTP504 was old ~240s streamed route with180s response bound, before resident d16f096 | Historical host/transport problems not model/kernel losses. Current 75GiB resident route physically accepted. Actual dirty-GPU ownership event was a genuine stop condition, since superseded by clean recovery; never bypass it. |
| CUDA historical C4 gate (CPU/GPU TODO Oct 24–26; serving/speculation TODO) | C8 timing held pending C4 superiority; original C16 arms executed with actual active8, not width16 | Old C8 omission superseded by measured C8. C16/32/64 offered-load timings do not qualify >8 native members. Remove the artificial dependency on smaller-width *speed superiority* for wider exploratory timing after width-specific correctness. |
| CUDA compiler ABI guard (CPU/GPU TODO source9→10→11) | 16/18 physical scopes refused before inference because optional CompiledKernel.io was None; actual handwritten ABI already bounded. Later12 faults hit stale accounting assertions | Guard/fixture corrected; fresh19-scope campaign passed. Do not count those preliminary refusals as lost kernels. No blanket ABI/ownership relaxation. |
| CUDA split-wave delivery 906ee775 and CURRENT_BASELINE | First pair improved commit→receipt20.36→0.13ms and TTFT180.20→145.35ms; reverse pair failed, and unchanged control also failed | Incomplete comparison; later 8d2a0f0f identified cumulative compiler-output exhaustion and fixed executable reuse (528/528 exact). Not proof eager delivery is slow or safe. Revisit current worker only if split-wave trace still shows post-commit waiting; preserve credit/final-root/retirement. |
| 6 Dec paired placement | X2 offline dependency failure preceded execution; later SDK assertion failed identically on both arms after successful output, stale 2GiB vs retained10GiB context | Infrastructure/fixture issues resolved. Subsequent ordinary A/B measured negligible gain; not worth repeating old consumer as-is. |
| 7 Dec staggered K/V pair | Both serving arms executed; full state/SDK campaign initially stopped on control's actual host fit | Timing evidence valid, state qualification incomplete at that checkpoint. Later selected 2B staggered K/V passed complete state/SDK, superseded. No reason to rerun the old control refusal. |
| 26 Oct benchmark container exit137; 28 Nov ROCm HTTP profiler | Cleanup escalation / profiler SIGTERM handling, some completed responses and trace records but incomplete lifecycle | Keep exploratory measurements separate from accepted end-to-end evidence. Supervise finite runs; do not infer kernel performance/correctness from process termination. |
| Older CUDA original-source/provider pins | Missing approved input/bundle/DSO or stale validator ABI prevented actual comparison | Unmeasured for that exact scope. Later ordinary paths qualify many small-model workloads; 27B same-contract CUDA oracle remains separate. Never substitute/repin reference data to force timing parity. |

Sources: [Current baseline](../../../docs/CURRENT_BASELINE.md), [model-execution](../TODO.md)
(14 Nov 134a571; 21 Nov populated-context and paged-state sections),
[memory/streaming](../../memory-and-streaming/TODO.md) (21/25 Nov),
[CPU/GPU optimization](../../cpu-gpu-optimization/TODO.md) (Oct finite
qualification and C16), [serving/speculation](../../serving-and-speculation/TODO.md)
(graph and native teacher-prefix sections), and the named Git commits.

## 3. Prioritized live opportunities

### A. Immediate, independent of wider model support

1. **Cold source + compiler parallelism.** At audit cutoff ssd_extent.rs capped both
   independent shard scanning and extent digest workers at four, not at measured
   throughput saturation. Whole-file hashes still require original order per
   shard. Sweep 1/2/4/8/16 workers on original held descriptors/bytes with admitted
   buffers/stacks; select actual throughput/memory behavior, no digest shortcuts.
   Current HIP native catalogue still spends ~15.6s in unique serial RTC.
   COMPILER_HOST=8GiB and SOURCE_HOST_BYTES=16GiB in hip/native.rs are conservative
   policy allowances, not measured per-worker peaks; module code bytes are not
   RTC memory. Measure isolated fresh compile/catalogue RSS/HWM/host availability
   and target/runtime/thread-safety; price bounded additional workers before
   launching, join on failure, load each module on original actor. No unqualified
   concurrent compiler or trust change. Existing exact-source reuse selected.
   Update: X2-01 now selected after actual1/2/4/8/16/32 screens;
   27B readiness82.483→59.656s,32-wide SHA36.0GB/s. X2-02:
   all remaining93 sources/code objects distinct; in-process threads
   serialize, independent16 processes give1.784s vs15.396s serial,
   all93 objects exact,32 gives1.665s at nearly twice sampled RSS.
   X2-02 integration selected: bounded native16 worker path under
   original8GiB, matched27B readiness60.904→45.986s,
   catalogue17.320→3.139s. Exact same-input CLI code objects,
   real child failure/joined serial fallback, all13 final phases and
   exact state/SDK pass. No hardware refusal or compiler-memory
   reduction asserted. See [measured update](PERFORMANCE_HISTORY.md#8-dec--select-native-hiprtc-compiler-workers).

2. **Large transfer candidate, then source/packing overlap.** Current
   bulk transfer primitive supports128MiB logical. 24MiB+direct packing led the
   second screen81.954s vs94.247s control. 64/128 with new packing96.492/95.747s,
   not limits/refusals. Matched24MiB+packing now selected:93.627→82.082s
   readiness, exact model/SDK replay. Examine remaining IO/packing/page allocation,
   small tails and dense borrowed upload. Larger sizes can be retested after
   a meaningful change; do not repeat entire sweep for count-only improvement.
   Existing cold selector gates wider transfers on native GEMM + nonzero weight
   padding; dense-only/no-padding/other backend bulk is not a measured loss.
   Consider separate authenticated source windows, boundary reuse, genuine
   two-buffer host prefetch and copy/consumer overlap under actual admission.

### B. Highest-value serving regimes

3. **Native active/cohort envelope and scheduler.** router/dispatch.rs fixes
   MAX_ACTIVE_PER_WORKER=8, MAX_CONTEXT_TOKENS=32768, MAX_TOKEN_OBSERVATIONS=512.
   QwenServingProfile allows only cohort_width=0|4|8, with 1–3 active falling
   back to sequential. Backends already support two-member subcohorts under
   width4/8 (resident_text/{cohort,hip_cohort}.rs, text_execution/prepared.rs,
   source_gdn/chunk/execution.rs). Test admitted max-width2 and active2/3 first;
   do not assume every catalogue/ABI/selector automatically supports it.
   Then separate offered/queued/active/max-members/max-tokens, measure C16/32/64
   with genuine physical widths and fair mixed arrivals. Widen complete
   per-lane state/metadata/greedy/catalogue/arena contracts rather than blindly
   editing MAX_ACTIVE. Measure 27B weight reuse and small-model bandwidth,
   latency/throughput/memory. Retain smaller tiers on actual fit.
   X2-03 selected: true standalone max2 and active2/3, exact original
   0.8B/2B/27B states; 2B C2~36→70tok/s, C1 unchanged, independent
   roots/queued refill, actual CLI Auto and reference HIP smoke.
   CUDA width2 remains separately unqualified. Active3 offered6
   is slower than active2's full pairs; revisit fill/fairness in X2-09.
   See [measured update](PERFORMANCE_HISTORY.md#8-dec--standalone-hip-two-member-cohorts-and-active23).

4. **Long-prefill regions.** FORWARD_SOURCE_MAX_CHUNK_ROWS=64
   (model-qwen35/plan/forward.rs), text_execution/layout.rs MAX_ROWS=64,
   CUDA layout MAX_ROWS=64, MAX_PROJECTION_INPUT_ROWS=8*64, router
   prefill_quantum=64 and max_tokens=cohort*64. Source GDN solve pads to fixed
   order64: wider region is not just a new limit; preserve ordered recurrence/
   rounding and independent lanes, reuse proven subregions. Measure 128/256
   token regions or shared projection/attention across multiple existing64
   state chunks. Existing CUDA1022 prefill was298.64 vs82.10ms vLLM, most gap
   before first token, and actual 27B short-prefill still trails vLLM.
   Use long prompts and mixed/ragged cohorts, not only47-token tests.

5. **Graph capture and dispatch.** Current vendor cubecl-hip compute/server.rs
   graph_prepare and begin_capture refuse when prepared native sets are active;
   native.rs configure_single_stream fixes Single/one stream. This is an
   eligibility/ownership boundary, not a graph benchmark. Existing shared
   CUDA CaptureWindow/CapturedResidentGraph, exact allocation/access graph
   owners and original completion mechanism provide a design basis, but ROCm
   provider calls, stable control buffers, scoped module/stream identities and
   capture lifetime need qualification. Historical CUDA full-logit graph
   comparison599cb289 measured only ~3.30/1.11/0.73% mean B2/4/8, actual loss
   of justification for *that* public selector, not all graph regions.
   Test compact greedy decode region on current runtime; measure host gaps and
   true graph children separately, never turn off active-set fence blindly.

6. **Provider scratch and shape admission — X2-04 qualified.** The old
   fixed64MiB provider ceiling and8-entry table are superseded by actual
   admitted scratch and a preplanned, host-leased exact geometry capacity.
   1,400 actual queries; current384 batch order64 direct/factored24/12MiB.
   1536 needs96/48,3072 needs192/96MiB. 64/128/256MiB operators
   physically exercised,16 factored geometries retained together;
   all executed cells exact. More scratch once fit has no established
   speed gain. Existing model default64MiB unchanged. Proposed32MiB
   whole-model scratch untested. >128 factored order still needs an
   implemented multi-panel layout, not a larger allocation. Actual
   wider model admission/geometry remains X2-06/07. Do not change stock
   arithmetic or silently select another Tensile traversal. See
   [baseline](PERFORMANCE_HISTORY.md#8-dec--actual-rocblas-scratch-requirements-and-planned-geometry-capacity).
   Existing qualified native gfx1151 1GiB opaque device allowance was itself
   reduced from8GiB by measurement (~194MB first-use increment). Use that
   precedent to review other conservative context/compiler/resident allowances.

### C. Memory-limited and wider product opportunities

7. **True streaming, not another one-page ring.** source_page.rs PAGE_BYTES=1MiB,
   RETIRED_PAGE_TRANSFERS=2. CUDA one-page same-stream runahead fb90d9ee lost
   38.323→39.281s; direct SSD→pinned/cache-bypass41.77s also lost. This says
   nothing about independently admitted second page/copy stream and larger
   authenticated pages (16/32/64MiB), especially real streamed Gemma/27B or
   constrained GPU routes. Use existing generic retirement ring; prove actual
   overlap and bounded memory. Avoid unnecessary streaming on fully resident2B.

8. **Context/output capacity.** Current forward context cap32K and public output
   observation cap512 are software limits; actual model position contract,
   memory, cancellation/response retention matter. First derive live fit with
   paged/COW and real hardware; test64K/128K only where source semantics support
   it. Reduce over-reservation from liveness rather than blindly raise host cap:
   cold.rs sums 7*root_bytes for initialization/snapshot peak plus per-session
   call scratch, compiler/context, metadata. Separate mutually exclusive phases
   when proved, reuse actual buffers. Keep actual OS/cgroup/UMA headroom checks.
   Longer generation needs bounded output retention/streaming backpressure, not
   an unbounded observations vector. Original trained MTP/speculation is still
   unimplemented/unqualified, not a measured loss; separate quality/rollback work.

## 4. Preserve genuine negatives; retest only with a reason

- 7 Dec larger attention/GDN region: exact + occupancy loss (248 VGPR fused vs
  24 tiled; reread variant still D8 slower). Broad two-activation-tile prefill
  d47ada12 had C1 gains but real C8 sustained losses7.57%/10.22%. A narrow
  short-prefill C1 selector is still plausible; diagnose split waves and compare
  current baseline before promotion. The 2B shared-prefill candidate's one split
  wave was included, cause unproven. Do not claim the kernels caused or didn't
  cause that latency without measurement.
- Stock alternate large BF16 solution (8 Dec) lost sustained2B C8 despite
  isolated exact GEMM gains; do not turn a global opaque selector back on.
- 6 Dec row merge synthetic2B SU0 was exact and faster than old stock, but0.8B
  relocated cyclic traversal had18,410 actual mismatches. Independent row merge
  for authentic proven order and current competitor kernel remains unqualified;
  don't generalize from symbol equality or hide the mismatch.
- 3cadc3b2 shared-pair CUDA A/B flips sign by order (~1% aggregate vs much
  larger drift): inconclusive for that route, not a universal loss. No blanket
  retry of measured lane-blocking, B8 head cache, ordered N16, M128, grouped
  transport, or mixed-prefill clustering experiments; their timing is real.
  Reuse retained mechanisms only with new shape/layout/backend or causal profile.
- 9204d75e unequal-frontier CUDA prefill produced actual state/logit divergence.
  Per-lane position/state contract must be implemented/proved first.
- Intentional pressure, cancellation, malformed source, unknown transfer and
  unknown module cleanup refusals are meaningful correctness evidence, not
  artificial benchmark limits to remove. No GPU reset, resource overcommit,
  reference repin, global cache trust or automatic clock changes.

## 5. Host-prioritized revisit order — user decision, 8 Dec

Authoritative live checkbox queue:
[model-execution/TODO.md](../TODO.md#8-dec--host-prioritized-performance-revisit-queue).
All eight opportunity families and still meaningful historical branches
are mapped there. This section describes feasibility, not a second queue.

Read-only inventory of pvl-x2 on 8 Dec, same clean source8f3242c4:
Ryzen AI MAX+395,16 physical cores/32 online logical CPUs, Radeon8060S
gfx1151, ROCm/rocBLAS7.2.4 present, GPU driver reports96GiB VRAM
(103,079,215,104 bytes). CPU-visible MemTotal32,483,084KiB
(~31.0GiB), MemAvailable15,132,104KiB (~14.4GiB) at observation,
GTT16,631,336,960 bytes, ~1.2TiB available on repo filesystem.
Do not add these UMA-related memory figures together as independent
capacity. GPU idle259,776,512 bytes, busy0, no KFD owner; only AMD
PCI display vendor observed. Original0.8B/2B/27B snapshot manifests
present; no new source IO/authentication or acquisition in this audit.
Prior physical qualification covers those model sizes in the recorded
short context profiles. Actual live fit and current provider identity
must be checked per new workload.

| Audit family | X2-local first | Later capability-dependent scope |
|---|---|---|
| Authentication and compiler | X2-01/02: worker scaling, measured compiler peaks, admitted concurrency | Host-02: only worker counts that truly exceed available CPU/RAM |
| Resident transfers | X2-05: dense, allocation, extent reuse, prefetch/overlap and larger windows after real changes | Host-03: discrete PCIe/device-specific transfer economics |
| Cohort admission | X2-03/06: max-width2, then16/32/64 starting small and extending on actual fit | Host-02: exact model/width/context cells that do not physically fit |
| Prefill | X2-07/12: larger regions, narrow and authentic retained kernels, long prompts | Host-01/02/03: CUDA-specific, too-large or architecture-specific cells |
| Graphs/dispatch | X2-08/09: compact HIP graph, shared mixed-arrival/eager-delivery trace | Host-01: CUDA-specific eager/graph revalidation |
| Provider scratch | X2-04 qualified: variable admitted scratch, exact planned geometry count; X2-06/07 wider models | Host-02/03: actual non-fit or provider-specific cases |
| Streaming | X2-10: independently admitted buffers and constrained resident envelopes | Host-01/03: constrained CUDA and discrete/separate-device transfer |
| Context/output | X2-11/13: source-valid context/output scaling and available trained MTP | Host-02/Inputs-01: actual capacity limits or absent source/reference |

The immediate X2 screens precede deeper X2 implementation work. No
requirement to buy hardware or postpone feasible work. Defer only an
actual hardware-incompatible or non-fitting cell (or a missing input),
preserve its measured/untested status and explicit resume condition.
X2's GPU cannot establish physical CUDA behavior. Previously available
RTX3060-class small-model execution is not proof of larger CUDA fit;
use an authorized suitable existing test host after X2 work when
available. New hosts should unlock only the recorded dependent scope.
Conditional-01 keeps measured negatives tied to their original
workloads; remeasure only for a concrete new hypothesis. Superseded
failures stay historical rather than creating a backlog of redundant
test reruns. Continue independent ready work if a particular cell
blocks. No change to safety, source authorization or existing backend
delivery order.
