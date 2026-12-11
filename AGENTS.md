# AGENTS.md

<!-- BEGIN common -->

## Common

### Shared conventions

- **Source of truth.** Live source, tests and executed results outrank dated
  prose. Follow the repository's planning entry point where it has one.
- **XDG paths.** Where the project owns user config, data, cache or state,
  resolve it under `$XDG_*_HOME/abird/<project>` — an absolute XDG base, falling
  back to `HOME` when unset. No legacy or alternate root.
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
- **Terse writing.** Keep code comments and docs succinct. Comments need not be
  full sentences; prefer symbols and fragments unless the user asked for an
  explanation or the topic is design-level or otherwise complex. Prefer bullets
  and engineering focus over prose in other docs.
- **Terse output.** Keep replies short and on point, preferably bulleted; avoid
  prose unless the user asked for an explanation. Be terse without dropping
  detail.
- **Git safety.** Commits are signed; never disable signing. Never push,
  force-push, tag, publish, deploy, or run destructive operations — history
  rewrite, `reset --hard`, branch deletion, or touching another agent's staged
  or uncommitted work — without explicit user confirmation for each action. A
  request to "commit" or "apply" is not authorization to push.

### Worktrees and scratch

- Add a linked worktree only when isolation is needed and repository rules allow
  it.
- Scratch: gitignored `.cache/` in either checkout; a short real temp path only
  when required. Budget 100 GB per repo across checkouts, check host headroom,
  and measure by free-space delta (`du` overcounts shared extents).
- Own your space: keep needed results, clear disposable scratch at closeout even
  below budget, and when retiring a handed-off worktree with no unique work
  delete its dedicated scratch/build tree under repo rules. Keep the primary
  checkout's normal build outputs.
- Any agent may delete a whole named `.cache/` tree idle >7 days after verifying
  path and inactivity (mtime alone isn't proof); never prune single files or
  `.cache/` itself, and leave active, retained or project-managed state. If
  nothing is safe, stop adding scratch and report it.

### Common language and tooling

#### Store hygiene (Nix)

- Refs: use `.#attr`, `/abs/repo#attr`, `git+file:///abs/repo` (pin `rev` for
  exact snapshots) or the flake's `self`. Never pass a live checkout to
  `builtins.getFlake` (`"/abs/repo"`, `"path:/abs/repo"`, `(toString ./.)`) or
  use CLI `path:` on one: the path fetcher copies the entire tree, including
  ignored files and generated output, even offline or in a dry run. Use `path:`
  only for prepared inputs and `--no-link` when nothing is retained. No result
  links inside build or cache directories: they pin store paths.

#### Rust

When working on a repo-owned Cargo project:

- Primary checkout: plain `cargo` into its normal `target/`, kept warm. Never
  set `CARGO_TARGET_DIR` or any build-dir override there.
- Linked worktree only: an absolute
  `CARGO_TARGET_DIR=<primary>/.cache/build/<worktree-id>/` — under the primary
  checkout, never the worktree, so seeding reflinks against `<primary>/target`
  (same filesystem) and the repo keeps one `.cache` to inspect and prune; a
  relative value would resolve against the CWD. Use repo-specified tooling where
  it exists; never share `CARGO_BUILD_BUILD_DIR`. Maximize reuse, don't skip:
  seed the non-workspace (registry) `deps/`, `.fingerprint/` and `build/`
  entries from the primary `target/` with `cp --reflink=always -a` and preserved
  relative paths. Cargo matches per unit, so identical-input entries are Fresh
  and the rest rebuild — a different toolchain, profile, target triple or
  feature set only reduces reuse, so seed anyway; an rlib without its
  fingerprint is never Fresh, and `build/` outputs are what kache cannot cover.
  No reflink support → copy only within the 100 GB budget, or skip. Never seed
  workspace-crate fingerprints or `incremental/`, and never hardlink or clone
  the whole target. Verify reuse (`fresh:true` in
  `cargo build --message-format=json`); keep kache where configured and don't
  assume it is active in every shell or that a reflink hits.
- Never prune the primary `target/` to retire a worktree.

#### JavaScript package installs

- Use the package manager and lockfile declared by the project. Let it manage
  its own ignored `node_modules/`; do not share mutable installs across
  checkouts.

<!-- END common -->

<!-- BEGIN repo-specific -->

## Repository

**Topology override:** `main` is the only persistent local branch and checkout.
Do not keep side branches/checkouts as coordination state. If exceptional isolated
scratch is required for a bounded investigation, reconcile or discard it and
remove it before the checkpoint/closeout.

Start with [.agents/plans/TODO.md](.agents/plans/TODO.md), choose the relevant
plan, and read its `TODO.md` plus the specifications it links. These TODO files
replace the old handoffs, status ledgers, evidence workflow and SHA inventories.
Git history retains superseded material; current source, tests and live plans are
the only tracking authority.

Read [.agents/plans/README.md](.agents/plans/README.md) before opening a plan —
it is the rulebook for the layout. A plan is `.agents/plans/<plan>/` with an
optional `README.md` (what it is and why it exists, plus design, decisions and
references sections, opened with its `Author:`/`Co-authors:`) and a required,
extensive `TODO.md` whose completed work is grouped under the commit that landed
it and whose open work sits under `## Uncommitted`.

- **XDG project:** `abird/zerogravity`.

### Plans and parallel work

Architecture, structure and naming follow
[STRUCTURE_AND_NAMING.md](.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md).
Model semantics belong to model crates; shared operators and physical owners
remain shared. Workload sizes and test ordinals are data, not production names.
Existing boundary debt is tracked in the owning plan; preserve numerical/source
identities and historical evidence while migrating actual consumers.

- `.agents/plans/TODO.md`: one checkbox and link per plan. Check it only when
  the whole plan is implemented and tested; partial milestones stay in its file.
- Keep transient agent scratch and execution logs outside tracked repository
  state. Durable decisions, open work and accepted results belong in the owning
  plan TODO and landing commit; Git history retains superseded checkpoints.
- The coordinator alone reconciles the shared plan: one writer, one serialized
  atomic update; parallel appends must not overwrite each other. A finished run
  file can be removed once its items are in the main plan; keep an interrupted
  run file until its work is recovered.
- Commit verified implementation, tests and plan updates together with explicit
  paths. After each commit, move completed items under that commit and carry
  unfinished items forward; do not create commits merely to record their own
  IDs. On a finished plan, check its one line in the plan index.
- When a plan grows long, move only completed sections into
  `.agents/plans/<plan>/archive/<date-or-milestone>/TODO.md` and link them from
  the live TODO.

No mandatory run receipts, source snapshots, per-file hashes, archives or
generated handoffs. Actual model/content hashes and numerical acceptance limits
remain part of the implementation wherever needed.

### Production code and qualification support

- **Simple, reusable Rust primitives.** Put model-neutral operations, resource
  owners and execution mechanisms in their shared library; reuse them across
  consumers rather than building parallel implementations. Prefer direct,
  composable APIs, borrowed data and existing Rust types, with static dispatch
  and zero-cost abstractions where they naturally fit. Avoid speculative
  abstraction, indirection and unnecessary allocations.
- **Performance without maintenance debt.** Choose a clean high-performance
  design when it is straightforward. Otherwise favor clarity and correctness
  first, then optimize measured hot paths with focused changes. Keep cold
  configuration, discovery and diagnostics out of inference loops. Do not
  add complexity or claim speedups without a concrete benefit.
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

- User turn budget: about 30 minutes. Finish at the next coherent signed
  checkpoint, with no unsupervised active work, then pause for continuation.
  Do not split helpers or checks into artificial acceptance milestones.
- Work in substantial end-to-end units with a concrete user-visible outcome.
  Bindings, readers, helpers and individual layers are usually internal steps,
  not separate acceptance phases or coordination cycles. Isolate a component
  when a concrete failure needs diagnosis, then return to the larger unit.
- Use subagents for substantial independent implementation, investigation and
  review. A correction or validation blocker in one task must not stop unrelated
  ready work; advance other models, backends or features in parallel where safe.
- Respect the user's agent roles and model settings. Architecture/design agents
  review and propose redesigns; the requested implementation agents apply them.
  Keep those roles explicit when delegating and handing off work.
- Current delegation: GPT-6.1 Sol xhigh for coordination, architecture,
  implementation, execution and review, per the user's26Oct instruction.
  Keep file, build and device ownership explicit across independent lanes.
- Return concise final reports. Keep intermediate tool streams and diagnostics
  in run-local logs; review changed source and executed evidence separately.
- Set `PYTHONDONTWRITEBYTECODE=1` for agent processes and use `python3 -B` for
  read-only preflight: imports must not add bytecode to sealed source packages.
- Use focused independent lanes where safe. Optimize time to the larger outcome;
  coordinate shared build/GPU capacity. Give implementers concrete invariants,
  interfaces, checks and completion criteria.
  The coordinator independently inspects code, results and failures before
  accepting or merging; an agent's report alone is not evidence of correctness.
- When fixes become circular or repeated fix/test cycles stall a task, assign
  focused root-cause work to an independent agent with explicit file ownership
  or ephemeral external scratch; keep `main` as the only persistent repository
  checkout/branch. Coordinate shared GPU, compiler and memory use so concurrent
  jobs do not invalidate results or contend needlessly.
- Parallel agents may inspect current `main` and prepare bounded external scratch
  or proposals, but only one owner writes a shared source surface at a time.
  Declare ownership/interfaces and integrate accepted bytes directly into `main`.
- Integrate completed, contained changes promptly, even within a larger unit.
  Reconcile agent results at useful checkpoints to limit drift and catch
  interface conflicts early; do not wait for every parallel task to finish.
- Commit ready changes in small logical units at useful checkpoints. Fix major
  source/refactor bugs first; track smaller qualification bugs separately.
  Reuse applicable batch evidence instead of inventing per-commit acceptance
  cycles; run the comprehensive gate on the assembled changes.
- After a commit batch, reconcile independent agent results against current
  `main`; preserve unique/unintegrated work without creating durable side
  branches or rewriting history.
- Batch related implementations and parallel contributions before validation.
  Use a small set of meaningful behavior, numerical and lifetime regressions;
  reuse shared fixtures and existing tests. Bindings, readers, helpers and
  individual changes do not each require a new test, review, physical-regression
  or acceptance cycle. Avoid granular check/evidence administration; the
  phase selector is for execution limits and targeted recovery, not a new
  approval workflow.
- During implementation, use compilation or narrow diagnostics when needed to
  resolve a concrete blocker. Avoid routine validation after every change.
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

The root README is user-authored: leave its bytes unchanged. The local
Renoir/gfx90c AMD launch hold remains. Use subagents for independent
implementation/review/test work; the main agent coordinates, reconciles,
decides and merges. Preserve unrelated user work.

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
