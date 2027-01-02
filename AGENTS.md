# AGENTS.md

<!-- BEGIN common -->

## Common

### Shared conventions

- **Source of truth.** Live source, tests and executed results outrank dated
  prose. Follow the repository's planning entry point where it has one.
- **Design.** Keep primitives small, clear and composable. Put them in the
  owning layer; reuse across libraries and consumers. Prefer direct APIs and
  zero-cost abstractions where practical. Avoid parallel implementations.
  Generalize to simplify design or accommodate likely extensions without
  needless complexity.
- **Performance.** Prefer simple, intuitive high-performance designs. Take easy
  allocation, copy and dispatch wins where they matter. Otherwise choose the
  simplest correct design; optimize measured hot paths without compromising
  maintainability.
- **Batch substantial changes.** Assemble related work, including parallel
  contributions, before combined gates. Reuse tests and fixtures; select a few
  meaningful behavioral, numerical and lifetime regressions as applicable. Run
  narrow checks for concrete blockers or risks, not separate build, test,
  review, evidence or acceptance cycles per binding, reader, helper, layer or
  commit. After fixes, rerun affected coverage; repeat broad checks when
  warranted or required.
- **Don’t overengineer tests, checks, pins, or evidence.** Prefer simple, direct
  tests that exercise real behavior. Reuse existing end-to-end checks, fixtures,
  and results where they still apply. Add coverage for a concrete bug, changed
  behavior, or uncovered contract; don’t build new harnesses, fixture matrices,
  or per-helper proofs unless simpler checks can’t cover a real gap. Record what
  ran, what passed, what failed, and what remains unverified. Don’t create
  snapshots, hashes, pins, or receipts just to document progress; pin exact
  identities when correctness, reproducibility, or a fair comparison depends on
  them.
- **Artifact claims.** Verify actual outputs for the exact revision. Distinguish
  build, runtime, signing and deployment.
- **Product and organization namespaces.** Use the product name for its
  executables, packages, libraries, environment prefixes, service/unit names and
  product-owned system paths: `/etc/<product>`, `/run/<product>`,
  `/var/lib/<product>`, `/var/cache/<product>` as applicable. Do not prefix a
  product with the organization name. Use `abird` only for shared organization
  namespaces (including structured configuration such as
  `services.abird.<product>`) and actual organization-owned identities. Preserve
  versioned and durable identities unless their explicit migration is qualified.
- **XDG paths.** User-scoped config, data, cache and state use
  `$XDG_*_HOME/abird/<product>`, with an absolute XDG base or the appropriate
  absolute `HOME` fallback when unset/empty. System services use explicit
  product-owned system paths, not a synthetic user XDG hierarchy. No implicit
  legacy/alternate root or automatic migration; a bounded transition may bind
  existing durable state explicitly until a fenced migration is verified.
- **Shared `.gitignore`.** Keep shared blocks mechanical; place repo-specific
  entries after them.
- **Preserve other work.** Never revert or overwrite changes you did not make.
- **Owned changes only.** Commit only the paths you changed for the request.
  Before committing, inspect `git diff --cached --stat`; if it lists files you
  did not touch, stop and ask — unless the user explicitly asked you to include
  them.
- **Ownership.** Do not edit another owner's plan or worktree unless the user
  explicitly asks. Follow the repository's rules for reconciling shared plans.
- **Clean pushes.** Do not push from a dirty worktree unless the user explicitly
  asked to include those changes; otherwise commit/stash your own change first,
  or push from a clean temporary worktree.
- **Writing.** Keep comments and docs succinct. Prefer symbols and fragments in
  comments unless explaining complex or design-level decisions or explicitly
  asked to elaborate. Prefer engineering-focused bullets over prose in docs.
- **Replies.** Short, direct, preferably bulleted. Avoid prose unless asked to
  explain. Be terse without dropping detail.
- **Git safety.** Commits are signed; never disable signing. Never push,
  force-push, tag, publish, deploy, or run destructive operations — history
  rewrite, `reset --hard`, branch deletion, or touching another agent's staged
  or uncommitted work — without explicit user confirmation for each action. A
  request to "commit" or "apply" is not authorization to push.

### Working material and commit hygiene

- **Do not commit generated evidence.** Logs, profiles, captures, dumps,
  comparison outputs, experiment exports, per-run manifests and hash receipts
  belong in ignored `.cache/` from creation. Remove them after the decision. A
  tool reading a generated candidate does not make it a source asset.
- Keep maintained code, selected product assets, original source/provenance and
  minimal reusable test fixtures with their normal source owners. Experiments
  take explicit input/output paths; builds and CI must not know plan phases,
  dated run directories or special exclusions for abandoned experiments.
- Update the owning README/TODO in place with current decisions, remaining work
  and brief relevant results. Git holds implementation history. Do not create
  checkpoint receipts, copied evidence inventories or executable pins merely to
  record progress. Functional content hashes and dependency locks remain part of
  their actual contracts.
- Before staging, inspect new files as well as the diff: distinguish maintained
  inputs from disposable outputs. A general request to commit completed work
  does not authorize adding diagnostics or intermediate artifacts. Stage only
  intended source, documentation and product assets; never force-add scratch.
- These rules govern older plans and shared templates. Do not reinterpret
  requests for continuity, verification or comprehensive context as permission
  to retain run output or create another evidence system.

### Worktrees and scratch

- Add linked worktrees only when isolation is needed and repository rules
  permit. Share immutable inputs and download caches; isolate writable outputs,
  generated projects, profiles, ports, device state and credentials.
- Scratch: gitignored `.cache/` in either checkout; short real temp paths only
  when necessary. Check host headroom. Budget 100 GB per repo across checkouts;
  measure free-space delta (`du` overcounts shared extents).
- Verify exact path, ownership and inactivity before cleanup; check for
  surviving processes and unexpected links. Preserve needed results and primary
  build outputs. Clear your disposable scratch at closeout even below budget.
  When retiring a handed-off worktree without unique work, remove its dedicated
  scratch/build tree under repo rules.
- Any agent may remove whole named `.cache/` trees idle >7 days after verifying
  path and inactivity (mtime alone isn't proof). Never prune individual files,
  `.cache/` itself or active, retained or project-managed state. If nothing is
  safe, stop adding scratch and report it.

### Common language and tooling

#### Linked builds

Where linked checkouts are permitted, enter the root development shell in the
checkout you build. Re-enter when switching checkouts. Use normal build commands
there. For scripts, `worktree exec -- COMMAND …` prepares the current checkout
automatically. `worktree prepare [checkout]` is optional.

Use Git’s worktree ID for managed outputs under
`<primary>/.cache/build/<git-id>/`. Keep primary defaults. No separate
registration, ownership tokens or command leases.

#### Store hygiene (Nix)

- **Tooling.** In trusted checkouts prefer pinned file entries where available
  (`nix develop -f dev.nix <shell>`). Even subflakes can acquire the enclosing
  tracked tree, including large assets, before package filesets apply. File
  entries may see untracked inputs.
- **Integration.** Use Git-aware CLI refs: `.#attr`, `/abs/repo#attr`,
  `git+file:///abs/repo` (pin `rev` for exact snapshots), or the flake's `self`
  in Nix. Keep lock updates explicit; use `--no-write-lock-file` for read-only
  flake automation.
- **Acquisition.** Never use CLI `path:` on live checkouts or pass them to
  `builtins.getFlake` (`"/abs/repo"`, `"path:/abs/repo"`, `(toString ./.)`). The
  path fetcher copies the entire tree, including ignored and generated files,
  even offline or in dry runs. Reserve `path:` for prepared inputs.
- **Retention.** Use `--no-link` when retaining nothing. No result links in
  build/cache directories; they pin store paths.

#### Rust

Prefer direct, composable APIs. Borrow when callers need not own data. Reuse
existing Rust types where suitable; favor static dispatch and zero-cost
abstractions where clear. Avoid needless indirection and allocations.

For repo-owned Cargo projects:

- **Primary.** Plain `cargo`, normal warm `target/`. Never set
  `CARGO_TARGET_DIR` or other build-dir overrides there. Never prune primary
  outputs to retire worktrees.
- **Linked.** Use repository tooling for isolated targets and seeding. Never
  share `CARGO_BUILD_BUILD_DIR` or override managed paths.
- **Manual fallback.** Only in linked worktrees without such tooling, set an
  absolute `CARGO_TARGET_DIR=<primary>/.cache/build/<worktree-id>/` under the
  primary, never the worktree. Relative paths resolve against CWD. The same
  filesystem enables reflinks from `<primary>/target`; one `.cache/` simplifies
  inspection and pruning.
- **Manual seeding.** Without a helper, seed matching registry `deps/`,
  `.fingerprint/` and `build/` entries together from the idle primary target,
  preserving relative paths with `cp --reflink=always -a`. Without reflink
  support, copy within the 100 GB budget or skip. Never seed workspace-crate
  fingerprints or `incremental/`, hardlink files or clone the whole target.
- **Reuse.** Maximize reuse. Cargo matches per unit: identical inputs are Fresh;
  others rebuild. Toolchain, profile, triple or feature differences only reduce
  reuse — seed anyway. An rlib without its fingerprint is never Fresh; `build/`
  outputs are what kache cannot cover.
- **Verification.** Check `fresh: true` in `cargo build --message-format=json`.
  Keep kache where configured. Don’t assume it’s active in every shell or that a
  reflink hits.

### Plans and parallel work

- Follow the [TODO spec](.agents/plans/README.md#todo-spec). Use
  `.agents/plans/TODO.md` for the index and `<plan>/TODO.md` for live work and
  verification. Only the coordinator reconciles shared plan state.

### Agent material

- Keep current repo-wide architecture, design, UX, contracts and runbooks in
  `.agents/docs/`. Keep useful working notes in `.agents/docs/notes/`, organized
  by subject or owner; promote durable conclusions into the owning doc.
- Keep plan-specific design, research and concise results in `.agents/plans/`.
  Put transient coordination, diagnostic scripts and run output in ignored
  `.cache/`; `.agents` is not a scratch or build-output directory.

### Archive consolidation

- `.agents/archive/` is the only archive root. Keep the archive tracked in Git.
  Consolidate only on explicit user request, not at closeout or on a schedule.
  Keep legacy paths readable until an authorized migration; do not add other
  archive roots.
- Verify the actual checklist, required gates and owning design before moving a
  plan. A Closed label or an accepted checkpoint is not proof of full
  completion. Do not archive an incomplete, blocked or paused plan without
  explicit user authorization for that plan. Keep current guidance and concise
  conclusions with the owner. Archive a completed checkpoint or superseded
  snapshot from unfinished work only if remaining scope stays visible with the
  live owner.
- Archive durable design, decisions and provenance, not raw run output. Use Git
  for previous implementations and experiment history.
- Use `.agents/archive/<year>-q<n>/{plans,docs,notes}/` (e.g. `2026-q4`). File
  by plan closure, document supersession or the events a note records, not by
  the move date. Create only populated buckets: `plans/` for plan records and
  standalone checkpoints, `docs/` for superseded standalone docs, and `notes/`
  for retired notes and handoffs.
- Preserve stable plan IDs, multi-file plan directories and exact verification
  details needed to support the conclusions. Update Closed index links and other
  references in the same change. When reopening an archived plan, restore it to
  the live layout and repair references.

<!-- END common -->

<!-- BEGIN repo-specific -->

## Repository

- **XDG project:** `abird/zerogravity`.

### Read first

- Start with the [current handoff](.agents/docs/CURRENT_HANDOFF.md), then
  [full implementation plan](.agents/plans/FULL_IMPLEMENTATION_PLAN.md) and
  [plan index](.agents/plans/TODO.md). Read the selected owning TODO and
  applicable contracts, actual source and evidence.
- The index owns delivery priority; individual TODOs own detailed work and
  verification. The handoff is the single continuation guide. Historical
  rationale and retired snapshots are recoverable through
  [retired context](.agents/archive/2026-q4/RETIRED_CONTEXT.md); do not
  require a complete historical reread for each takeover.

### Checkout policy

- `main` is the only persistent local branch and checkout. Do not create
  additional branches or worktrees for routine implementation, profiling
  or review. Use bounded external scratch for exceptional isolation;
  reconcile or discard it before the checkpoint or closeout. Do not
  duplicate primary build caches.
- Use plain Cargo in the root development shell with the normal warm
  `target/`. Worktree tooling does not override the single-checkout policy.

### Host safeguards

- Author source, docs, tests and runners on `pvl-a1` main. Stop using
  `pvl-l5` for work. Earlier host assignments are historical.
- X2 is for authorized CPU and AMD testing, not source work. Before a
  physical run, record the VRAM/KFD baseline, stay within admitted capacity, and
  verify that our incremental resource use is released. Never reset, reclaim,
  restart or kill another owner's workloads.

### Plan-specific rules

Architecture, structure and naming follow
[STRUCTURE_AND_NAMING.md](.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md).
Model semantics belong to model crates; shared operators and physical owners
remain shared. Workload sizes and test ordinals are data, not production names.
Existing boundary debt is tracked in the owning plan; preserve numerical/source
identities and historical evidence while migrating actual consumers.

- Commit verified implementation, tests and plan updates together with explicit
  paths. Keep interrupted run files until their work is recovered.
- Keep qualification evidence with its owning plan. The live ROCm evidence is
  with its owners: [model execution](.agents/plans/model-execution/evidence/),
  [serving](.agents/plans/serving-and-speculation/evidence/), and
  [memory](.agents/plans/memory-and-streaming/evidence/).
- No mandatory run receipts, source snapshots, per-file hashes, archives or
  generated handoffs. Actual model/content hashes and numerical acceptance
  limits remain part of the implementation wherever needed.

### Production code and qualification support

- **Deliver models through the product in the same phase.** Connect each
  supported source/backend to the shared SDK loader, ordinary `run` and
  `serve`, and applicable discovery and controls. Verify real generation and
  HTTP delivery, cancellation and release; document acquisition, usage and
  limits. A private worker or test-only HTTP adapter is not delivery. Keep
  diagnostics separate and report concrete blockers rather than silently
  deferring registration or exposing unsupported behavior.
- **Share the whole fast path by default.** For every model, format and
  backend, reuse or extend the shared implementation wherever contracts match.
  This includes arithmetic, kernels, routing, batching, fusion, scheduling,
  device buffers, lifetimes, completion **and the connections between operations**.
  Migrate compatible existing callers too. Sharing a kernel while copying its
  outputs through the host or bypassing its prepared schedule is not reuse of
  the fast path. Keep cold configuration and diagnostics out of inference loops.
- **No implicit performance forks.** A separate implementation of otherwise
  shareable work requires the user's explicit, scoped opt-out for specialized
  performance and a measured end-to-end benefit. General implementation
  approval is not an opt-out. Isolate genuinely different semantics; preserve
  all compatible work and the original safety and numerical contracts. Follow
  the [composition review](.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md#fast-path-composition).
- **Start from the winning peer.** Before choosing optimizations, state the
  fastest matched llama.cpp or vLLM result and the excess seconds before and
  after first text. Inspect how the winner does the work: actual backend,
  batching, packing, kernels, data reuse and scheduling. Distinguish observed
  execution from source-based hypotheses. Adapt compatible techniques at the
  shared owner. Choose a batch that can close a substantial part of the gap;
  rethink the approach if it cannot. Include small wins without letting them
  drive the plan. Self-comparisons diagnose changes, not competitiveness.
  If a matched peer is missing, say so; don't substitute a different workload.
- **Implement in bulk before testing.** For every performance pass, use
  existing profiles, plans, past results and remembered lessons to choose a
  substantial series of compatible, high-confidence improvements. Start with
  the largest excess seconds on matched real workloads. Fix shared operations,
  their connections and affected callers together. Keep implementing while
  known, in-scope wins remain; don’t stop just because a change is runnable.
  **Never benchmark just one or two implementations** unless the user
  specifically requests that benchmark or explicitly assigns a single
  implementation. Files, helpers, formats and call sites don’t count as
  separate optimizations. Don’t pad the batch with unrelated changes.
- **One validation batch.** Defer routine builds, tests, profiles, real-model
  runs and benchmarks until the series is assembled. During implementation,
  use a narrow non-benchmark check only to unblock a concrete problem. Reuse
  valid evidence. Combine correctness, lifetime, serving and matched performance
  checks, then run the required final gate. Fix related failures together and
  rerun affected coverage. Verify selected paths and prior wins, report only
  measured gains and re-rank by remaining excess time at the batch boundary.
- **Recheck direction during long runs.** Ask which known costs the current
  batch removes and whether all compatible callers share the fast path.
  Don’t turn a reminder, stale measurement or checkpoint into a benchmark
  trigger. Queue missing attribution for the combined run; if blocked, name
  the blocker and continue with the largest unblocked work.
  [Pi](.pi/extensions/zerogravity.ts) prompts on the first active request,
  after compaction or branch changes, then every 12 requests or 10 minutes
  (whichever comes first, on the next request). This strategy reminder is
  separate from the active job watchdog below.
- **Compound small wins.** Accept repeatable net-positive optimizations even
  when individually small, especially simpler shared primitives and lower
  dispatch, bandwidth or allocation overhead. Select by actual regime; a
  modest documented trade-off or regression elsewhere need not reject a
  beneficial scoped path. Review old neutral/mixed decisions for missed
  positives. Qualify compatible changes in coherent batches; do not require
  an arbitrary minimum gain or a full campaign per helper. Preserve numerical,
  ownership, admission and completion contracts; separate pre-existing
  variation and missing evidence from candidate-caused failures.
- **Optimize real workloads, not microbenchmarks.** Everyday (~1K), Standard
  (~2K), extended (~8K), Long (~16K) and larger source-valid, admitted contexts
  drive text-serving optimization. Micro32/8 is a diagnostic for launch,
  decode, cold/fixed costs and regressions; Short128/128 is a rapid small-request
  check, not a substitute for real contexts. Prefer no regression even there,
  but do not veto a repeatable real-workload gain or a clean qualified
  foundation for longer contexts solely for a modest Micro/Short cost.
  Consider absolute latency, actual delivered work, TTFT, decode/ITL,
  throughput, memory/fit, fairness and maintenance, not equally weighted
  percentages or dispatch counts alone. Verify a meaningful context/shape
  trend on affected workloads; use scoped selection when it has a clear net
  benefit without needless complexity. Keep Micro/Short fast iteration,
  test Everyday/Standard for material serving decisions, add 8K/16K and
  larger cases for context-scaling changes as fit permits. No mandatory
  all-profile campaign per helper. Revisit older short-only/shape-limited
  rejections when longer work, repeated dispatches, current layout or fit
  can change their economics; distinguish untested, already recovered,
  actual losses and correctness failures. Preserve original numerical,
  source, ownership, admission and completion contracts. See
  [workload policy](tools/serve-workloads/README.md).
- **Matched feedback at batch boundaries.** Include comparable vLLM and
  llama.cpp workloads in the first applicable combined run after correctness
  qualification. Don’t wait for unrelated models or fixtures. Report scope,
  missing comparisons and losses. This does not override the batching rule
  or replace final qualification.
- **Policy limits are not performance results.** A test/runtime software
  refusal leaves a candidate unmeasured. Fix bounded policy constraints
  when authorized while preserving actual admission and ownership; if
  authorization is needed, ask the user before abandoning exploration.

- Keep test assertions, expected outputs, fixture prompts, testcase schedules and
  reference-data catalogues in Rust test support. Unit tests use `#[cfg(test)]`
  modules; integration helpers and fixtures belong under `tests/support`.
  Standalone qualification harnesses need an explicit diagnostic target.
- Ordinary libraries, model loading, operators, scheduling and run/serve paths
  must not depend on test helpers or qualification harnesses. A feature gate
  alone does not separate them when production enables that feature. Extract
  genuine execution primitives for both callers; keep comparison, case and
  fault orchestration in qualification support.
- Model semantics validate actual source/configuration, shapes, IDs and state
  extents independently of the test matrix. Backends reject missing kernel
  implementations explicitly. Preserve real model geometry, numerical
  contracts, executable source/image/ABI identities and ownership constraints;
  these are not fixtures merely because they contain constants or dispatch.
- Do not rename a testcase whitelist as a capability descriptor, admit an
  unsupported shape through metadata, or silently select another captured
  case. Preserve a finite captured route explicitly as qualification support
  until genuine runtime support exists.
- Review callers, module exports, includes, dependency edges and enabled
  features for this separation. Enforce it through review and these conventions,
  not additional placement-policy tests. Keep meaningful numerical, runtime,
  state, cancellation and physical ownership tests for behavior changes.
- **Preserve reusable performance primitives.** A negative A/B on one model,
  shape, backend or device rejects that production selector/consumer; it is not
  grounds to delete a clean reusable implementation. Keep model-neutral kernels,
  transports, layouts, scheduling transforms and ownership/completion mechanics
  dormant and composable with zero production consumers when useful elsewhere.
  Remove temporary benchmark probes/runners/selectors and model-specific wiring.
  Delete a primitive itself only when it is incorrect/unsafe, violates numerical,
  ownership or resource contracts, or is strictly superseded by an equivalent
  retained primitive. Record that distinction in the owning plan so future work
  can remeasure the primitive on other models/hardware without reconstructing it.

### Execution cadence

- Continue autonomously across verified signed checkpoints until asked to
  stop. Summarize each phase briefly and continue without waiting for a
  prompt. Keep jobs supervised and respect authorization and process limits.
  Do not split helpers or checks into artificial acceptance milestones.
- **Supervise through shutdown.** Prefer short, separately bounded jobs.
  Before launching longer work, arrange active checks at most 20 minutes
  apart; use independent checks at most 10 minutes apart for remote,
  profiling or other risky work. Check real progress, local and remote
  children, log growth, free space and resource release. Keep supervision
  alive through handoff and shutdown. Never block these checks on `attach`,
  a timeout parameter, a completion notification or a request-only reminder.
- Bound diagnostic output, reads and shutdown waits **on the execution
  host**. Use [the serving lifecycle](tools/serve-lifecycle.py) for owned
  comparisons; reuse `BoundedLog` (≤8 MiB) for diagnostic children. No
  uncapped file redirection, whole-log reads, unbounded `wait()` or reused
  scratch launchers without these safeguards. Report stalled shutdown within
  60 seconds. No follow-on jobs after stalled progress or incomplete
  retirement. Get explicit approval before termination or deletion.
- The [project Pi watchdog](.pi/extensions/zerogravity.ts) blocks `jobs
  attach` and wakes the agent every eight minutes for tracked background
  jobs. Review `jobs list`, then check the execution host. It does not
  survive Pi exit or replace independent monitoring of remote children.
  No long jobs if monitoring is unavailable.
- Work in substantial end-to-end units with a concrete user-visible outcome.
  Bindings, readers, helpers and individual layers are usually internal steps,
  not separate acceptance phases or coordination cycles. Isolate a component
  when a concrete failure needs diagnosis, then return to the larger unit.
- Parallelize independent lightweight work with subagents where useful.
  One coordinator serializes Rust builds, downloads, model runs and other
  CPU-, memory- or GPU-intensive work across hosts. Keep edits disjoint.
  Batch related fixes around a product outcome. If one part is blocked,
  advance other ready work without widening permissions.
- Return concise final reports. Keep intermediate tool streams and diagnostics
  in run-local logs; review changed source and executed evidence separately.
- Set `PYTHONDONTWRITEBYTECODE=1` for agent processes and use `python3 -B` for
  read-only preflight: imports must not add bytecode to sealed source packages.
- Coordinate compiler, memory and device use. Keep validation jobs
  supervised; never replace a test binary while a suite depends on it.
  Inspect code and results directly. Diagnose repeated failures at the
  cause before resuming the larger change.
- Commit ready changes in small logical units at useful checkpoints. Fix major
  source/refactor bugs first; track smaller qualification bugs separately.
  Reuse applicable batch evidence instead of inventing per-commit acceptance
  cycles; run the comprehensive gate on the assembled changes.
- Use the phase selector for execution limits and targeted recovery, not as a
  separate approval workflow.
- Validate the assembled batch with the required numerical/source/state,
  physical ownership/fault and serving checks. Gather failures, fix related
  failures together and rerun affected coverage; keep evidence scopes distinct.
- Run the complete `scripts/check.sh` gate last, before accepting the final
  tested batch. Avoid repeated full gates while adjacent planned implementations
  remain. Repeat broad checks only for relevant changes, failures or unresolved
  concerns; preserve all required real-source and physical validation.
- Reuse applicable accepted evidence for unchanged paths. Avoid redundant
  baseline runs and per-helper freeze, receipt or release administration.
- Keep active tool-session jobs with the initiating agent until completion.
  A session ID alone is not an ownership transfer. Verify live supervision and
  result retrieval before ending the old owner; otherwise keep its turn active.
- Inspect every case's semantic and cleanup results before reporting a batch
  pass. Successful cleanup or the last passing case cannot establish earlier
  results; preserve interrupted and failed scopes separately.
- Continue already authorized substeps without requiring another user prompt.
  Report completed end-to-end behavior, the concrete blocker and the next larger
  milestone; test counts and receipts do not substitute for working behavior or
  measured performance.

### Implementation boundaries

Preserve one Rust mathematical engine, immutable source identity, independent
StateRoot ownership, the physical ResourceArbiter, fair workers and actual
completion/quarantine. Run checks appropriate to the change and the complete
`scripts/check.sh` gate before accepting an implementation phase. Use
`CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py --require-private-network -- bash scripts/check.sh`
for actual user/network isolation with already approved inputs. On a connector
whose outer Bubblewrap shares networking, supply the private netns explicitly with
`bwrap --unshare-net --bind / / --dev-bind /dev /dev --` before `python3`; the
harness accepts that child only when it is loopback-only, differs from PID 1's
network view and inherits no sockets. Never bypass `--require-private-network`.
Allow up to eight
Cargo build jobs by default; reduce for observed memory pressure or explicit
resource-sharing constraints. Runtime/test thread limits remain separate. GPU/model
changes also require their relevant real source, state, cancellation and
physical tests; compilation or mocks do not establish inference support. Inspect
changed code and failed/interrupted tests when resuming; Git IDs are source
references.

When applying externally prepared source bytes, ensure modification times are
fresh enough that Cargo cannot reuse stale build products; unchanged bytes may
need a narrow timestamp refresh before rerunning the same affected checks.

The root README is user-authored. Leave it unchanged unless the user
explicitly requests or approves edits.

The Renoir/gfx90c AMD launch hold remains. Preserve unrelated user work.

### Dependency acquisition and practical reproducibility

User direction (28 Nov): do not turn reproducibility into an artificial
restriction on implementation. Prefer the simplest standard package-manager
workflow and the current supported dependency versions.

- Routine acquisition of build dependencies needed for the requested work,
  including declared Nix SDKs, toolchains, native libraries and Cargo sources,
  is authorized. Use normal Nix realization with configured trusted binary
  caches and hash-verified source fetchers; e.g. `nix build .#default`.
  Do not default Nix to offline/no-substitution mode or require fresh approval
  merely because a declared store path is missing. Use normal retries,
  configured alternative caches or standard source builds as appropriate.
  A cache miss or transient upstream failure is not proof of an unavailable
  dependency. Inspect the actual failure before declaring a blocker.
- Separate acquisition from execution. Fetch required declared inputs before
  entering the isolated qualification environment (e.g. `cargo fetch --locked`
  when the local Cargo cache is incomplete). Keep compilation in the Nix
  sandbox or the existing locked/offline qualification workflow. Explicit
  offline requests and inference/model-acquisition policies still apply.
- Keep one authoritative dependency resolution (flake.lock, Cargo.lock and
  the existing toolchain declaration). Use compatible dependency requirements
  and the normal upstream package set; do not invent additional exact pins,
  host-path restrictions, source-checkpoint gates or manual approval steps
  without a concrete correctness, compatibility, security or measurement need.
  Update dependencies/locks normally when the task warrants it; explain and
  validate material updates. Do not repin merely to hide a transient fetch
  failure or reproduce a historical environment for unrelated work.
- Preserve exact identities where they are actual contracts (authenticated
  model contents, numerical/ABI compatibility, state and resource ownership,
  reproducible releases and controlled comparisons). A historical SHA, version,
  fixture or host in a handoff is evidence, not a new restriction on routine
  development. Reuse applicable accepted evidence; add checks/pins only for
  meaningful failure modes.
- Keep configured trust, signatures, integrity verification, licensing and
  sandbox boundaries intact. New model weight downloads, exceptional manual
  SDK installations outside the declared dependency workflow, changes to trust
  or device privileges, recovery actions and unrelated acquisitions still need
  applicable authorization. No silent deployment or system configuration change.

These rules supersede older handoff wording that requires an extra approval
for ordinary declared build dependency acquisition.

### Repository language and tooling

- Rust ships the engine and CLI; the CLI frontend owns its npm lockfile in
  `crates/zerogravity-cli/web/`. Keep those dependency workflows separate.
- See [Development](docs/DEVELOPMENT.md) for the pinned toolchain and checks.
  The implementation gate and physical tests above still apply.

<!-- END repo-specific -->
