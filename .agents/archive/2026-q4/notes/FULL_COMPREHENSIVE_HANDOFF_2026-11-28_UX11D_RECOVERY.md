# ZeroGravity — comprehensive recovery handoff through UX-11D

28 November 2026 · Recovery/navigation snapshot requested by the project owner.

**Start here:** the latest UX-11D implementation was interrupted while being
recovered and qualified. Read §§0–13 before the appendices. Recover actual
source, ownership and terminal results first. Do not replay the old patch
blindly, restart accepted campaigns, or assume a previous message's status
is still current. This file is a comprehensive requested navigation snapshot,
not a replacement tracking system. Live source, owning plans and executed
results are authoritative. Earlier continuation prompts are historical.

Companion: [NEXT_AGENT_2026-11-28_UX11D.md](NEXT_AGENT_2026-11-28_UX11D.md).

## 0. Current position and exact authority

**Latest signed source checkpoint observed at handoff close:**
`ac35fb14b8dcc059deeede24cecba8712decf9da` —
`feat(ux): qualify source routes and wire native GPU package runtime`.
The recovering session signed D while this document was being assembled.
The immediately preceding UX-11C source was
`d2a96f457a266fd54d7bf474dfb089859871493c`.
Initially HEAD was C, main 35 commits ahead of the local tracking ref;
at capture it was D, 36 ahead of `3156ce45750e838c7ace72dc7d8c0c06aa762c3b`,
with empty index and no remaining unstaged D implementation files.
The unrelated Cargo.toml and programmable-service queue/design changes
remain. Do not assume HEAD is still ac35fb14 on takeover: inspect actual
state and only finish remaining qualification. Appendix D preserves the
initial interruption, exact final signed delta and observed Git state.
Do not replay or undo D.

**D source implementation and focused host-local qualification landed;
package realization and the full assembled gate are open.** Actual source-aware
UI/planner refusals and host-local configured Auto→CUDA execution have
passed. The full pinned Nix package has evaluated, but its ordinary
wrapped executable has not been independently realized and physically
qualified in this handoff. A cancelled/failed acquisition is not a
successful installed package. The exact L5 HIP capacity refusal remains.

Two prior reproduction jobs were running when this handoff started, then
returned exit 0 and successful joined retirement before document creation.
We inspected their actual logs and terminal receipts; no duplicate GPU
work, cancellation, acquisition or source implementation was performed
by this documentation turn. Do not claim transfer of a running job just
because its ID is in a handoff. See §6 and Appendix D.

**Source authority:** `dotlink---l5` only,
`/home/pvl/spaces/abird/src/zerogravity`. Main is the only persistent
branch and checkout. X2 and A1 are execution/test hosts only. X2 previously
synchronized through the signed P3C close `72de2442`; revalidate before
any later exact incremental bundle. Do not assume L5, X2 or A1 has the
same HEAD or installed runtime. Read AGENTS.md; preserve user-owned root
README, unrelated Cargo.toml debug-profile changes, shared queue edits
and the separate programmable-service plan.

## 1. Read order for complete context

Read these in sequence, relative to the repository. The main body here is
a map to the full historical corpus, not permission to skip the applicable
contracts.

1. AGENTS.md.
2. .agents/plans/README.md and .agents/plans/TODO.md (only relevant ownership
   and active ordering; do not reconcile other owners' work).
3. .agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md.
4. This document, §§0–13, then Appendix D (recovery) and relevant A/B/C.
5. .agents/plans/FULL_IMPLEMENTATION_PLAN.md, especially §§1, 2.1–2.3, 3–6.
6. .agents/docs/CURRENT_HANDOFF.md (latest D/C/A/B/P3C sections, then the
   relevant historical sections), .agents/docs/CURRENT_BASELINE.md.
7. .agents/plans/cli-device-routing/README.md and TODO.md;
   .agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md (UX-11);
   NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md and LIVE_MODEL_PERFORMANCE.md.
8. .agents/plans/platform-and-release/TODO.md and docs/CLI.md, actual
   flake.nix, nix/{default,native,dev,gpu-runtime,workspace,checks,cross,
   module,source}.nix, scripts/cuda-nix-include-view.sh, Cargo manifests
   and lock files. Check actual runtime/toolchain selection.
9. .agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md §§0–13,
   then Appendix F. Appendix E and linked earlier packs preserve the
   entire original design and preceding chronology. Its OA-7E prompt is
   obsolete: OA-7E was accepted at 1585b579.
10. Relevant source/format, physical/state, numerical, serving and structure
    specifications in §12. Read actual changed callers/tests before editing.
11. Once D has a coherent accepted checkpoint or an explicit acquisition
    blocker, read the ROCm owner TODOs, current baseline, P3C narrative,
    ordered phase-3 plan and earlier rejected experiment evidence before P3D.

## 2. Engineering contract and user decisions

Elegant, simple, clear, intuitive and composable Rust. Favor zero-cost
abstractions and direct high-performance hot paths when maintainable;
otherwise prefer simple code and selectively optimize measured hot areas.
Scale across models and hardware with maximal useful shared primitives.
Use mature optimized mathematics and address substantial bottlenecks
before marginal dispatch/pinning/fixture work. Preserve correct reusable
model-neutral primitives even when individual production selectors lose;
remove temporary probes and losing wiring, not the valid primitive.

Maintain exact source, numerical, layout, state, resource, ownership,
completion and cancellation semantics. Source-reference and native
profiles are distinct, not a hidden quality trade. Do not grant support
from metadata, feature compilation, device inventory or synthetic fixtures.
One original Runtime/ControlPlane, one host action slot, original
registration/selection/configuration, StateRoot/SessionAuthority,
ResourceArbiter, source/cache/transfer owners, scheduler/workers, listener
and original receipt. Protocol resources and UI observations do not own
model sessions or another scheduler. Unknown completion is fenced/
quarantined, not retried as a known-ready root.

No excessive test, evidence or pinning granularity: batch coherent work,
reuse unchanged accepted evidence, run meaningful actual changed-consumer
checks and the final assembled isolated gate. Target roughly 30 minutes
per turn, substantial end-to-end validated checkpoint, then pause. Do not
promise indefinite background work or destroy another owner's process.
Use actual evidence, not a planned command or successful compile, as
acceptance. Sign all commits. Never push unless explicitly asked. No
destructive Git operations, privilege changes, GPU resets, unrelated
cache cleanup, implicit model/SDK downloads or deployments.

User's priority on 28 Nov: before further performance work, correct UX
navigation and presentation, task progress, reliable diagnostics and actual
runnable-route guidance. Keep product minimal and intuitive, reveal
details on demand. User explicitly requested durable logging in interactive
hosts/services and proper errors at their origin. D is the remaining
usability/package recovery; then resume measured ROCm work.

## 3. Canonical architecture from the beginning

The original [October 10 master plan](../../../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](../../../docs/VISION_SCOPE_AND_PRINCIPLES.md), [reference architecture](../../../docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
and [engineering specification](../../../../docs/ENGINEERING_SPECIFICATION.md)
remain the foundation. The first reachable Git commit is
`be95424837deb7919adf34503db71d27d3ad3adb` (October 13).
Appendix E of the OA-7D pack and its earlier chain preserve the complete
earlier design, phases, decisions, rejected approaches and source maps.
Appendix C below reproduces the canonical architecture contract from that
pack and points to every engineering document; historical status is not
current authority.

Keep four concerns distinct: fabric/runtime (lifecycle, scheduler,
placement, physical/state publication); model semantics and planning
(authenticated task, roles/axes, shapes, math/state effects);
implementations (native ops, optimized library kernels, captured commands,
optional compiled closed regions); physical backends (CPU, CUDA, HIP/ROCm,
Vulkan and future devices). One mathematical engine, not independent
backend engines. HF/Transformers source and Safetensors/GGUF primary;
no mandatory ONNX conversion or external graph SDK. Verified source →
authoritative semantic ModelProgram/ForwardPlan → prepared executable.
TaskPipeline and model/internal kernel regions are different levels of
composition; optional compiler graphs are not a second canonical IR.
MIGraphX/TensorRT are optional closed-region/whole-program providers at
the graph compilation layer, preferably programmatically constructed;
IREE and ONNX Runtime later, optional graph import separately qualified.

One logical StateRoot publisher; private GPU candidates and readiness
are not publication. All state domains must advance compatibly before
output is visible. Immutable source/descriptor identity and actual
physical leases retain ownership. Prefix/COW/page reuse must preserve
complete domain compatibility. One physical arbiter, actual persistent/
context/workspace/transfer accounting, headroom, UMA overlap; no hidden
reclamation/grant. Original cancellation/completion/retirement/fence
authority. These constraints apply equally to UI, SDK, API and future
agents.

## 4. Accepted progression, historical chain and delivery order

Bounded Phase 1 foundations accepted at d5030ad4. UX-1–10 exit at
1b8de1cb; UX-P minimal/toolbar-free mouse and keyboard, exact context
actions, responsive split/scroll, Dark/Light/Auto, model-local backend/
device choice and running-model performance telemetry accepted. Existing
native and attached Web clients share original Runtime, host slot and
typed config. The prior packs contain full per-slice acceptance and
physical evidence, including CPU/GGUF, HF original CUDA/HIP, portable
Vulkan and bounded compiled/captured/provider seams. No broad support
beyond qualified geometries and consumers.

OA-1–5: current-capability OpenAI-compatible Models, Responses,
conversations, exact input-token counting, background work/replay and
Chat/legacy Completions accepted. OA-6A/B/C: native BERT encoder,
shared embedding Runtime and gated public wire fixture-qualified; actual
trained MiniLM parity and built-in registration still require authorized
source qualification. OA-7A/B/C/D: original learned Gemma audio encoder,
shared authenticated audio/language source and actual conditioned decoder,
native speech transcription and bounded public multipart WAV adapter.
Actual installed OpenAI SDK 2.33.0 transcription "Hello world", 41 input /
3 output /44 total; OA-7D gate 2595/0/112 (324 suites). Source-specific
test-adapter eligibility; not broad speech accuracy, GPU audio or built-in
public Gemma eligibility.

**Post-OA-7D chronology:** every landing through C is preserved exactly
in Appendix A (committed current-handoff narratives) and Appendix B
(Git sequence, changed paths and engineering plan/document deltas).
1585b579 OA-7E: actual Spanish learned translation reference and distinct
native English task/public adapter accepted, "Hola mundo" → "Hello
world", actual learned SDK, input56/output8 and internal source/stop usage
preserved; complete gate passed. Built-in Gemma speech remains native-only.
4735621b OA-9A: bounded native text Realtime accepted through actual
OpenAI SDK/websocket consumer, not full audio/image Realtime.
3ce1d39b OA-10: actual supported-capability compatibility closeout,
honest refusal and SDK object audit. 02b4fbb2 ordinary public benchmark
and bounded Phase 2 exit: CPU original cached GGUF canonical listener,
all three text routes exact IDs/usage/finish and 16/16, native peak2;
source-free comparator/lifecycle/matrix; complete gate 2603/0/112
(326 suites). This is bounded current-capability exit; unsupported
synthesis, image generation, trained embedding and advanced Realtime
remain open rather than being faked. See serving TODO and OA design.

50f6e276 + b4c52d4c P3A: real native ordinary cold cohort selection and
exact configured ROCm envelope, public-path readiness, 2603/0/112
complete gate. X2 original 0.8B/2B C1/C8, 27B C1 and explicit sequential
controls passed. 56e0aed3 restored pinned optimized vLLM on X2. P3B
f79dce28/c0440c15/4f148fed/5990d9aa compact device feedback, corrected
owned benchmark shutdown grace, fresh 0.8B paired baseline. P3C
54b2c910/72de2442 source-exact RMS regions/flattened recurrent gate and
actual A/B, fresh 2B and 27B C8 pair. See §8. User then interrupted
optimization for UX-11A/B at f2d96eeb, logging design 6986470e, and C
at d2a96f45. D source landed at ac35fb14 during handoff; remaining
qualification is the present recovery.

Ordered next work: finish D's actual acceptance (or clearly bounded
source checkpoint with explicit package blocker) and assembled gate;
P3D measured temporal/recurrent/attention/projection costs on ROCm;
fresh paired 27B C1; complete matched ordinary benchmark campaign and
match/exceed optimized vLLM AMD, then CUDA, then Vulkan, then concrete
optional MIGraphX/TensorRT/IREE/ORT. Use live full plan for remaining
foundation generalizations, multimodal, state, scheduling and deployment.
No bare "next" authorizes acquisition. Trained MiniLM, TTS/streaming
audio, actual image generation/edit/variation require appropriate learned
source/capability and explicit acquisition where needed; independent
ready work may continue while acquisition is blocked.

## 5. UX-11A/B/C accepted boundaries

### A/B: presentation and actual task observation

Wide rail holds ZeroGravity + active profile; no Navigation title or
global top bar. Narrow shell retains compact Nav, including tiny terminal
ergonomics. Explicit s/Ctrl-F/click focuses local search, bare 1–9
navigation outside search, Alt+1–9 during search; Esc/Enter/Tab returns
list focus with filter retained, Ctrl-U clears, Alt+s Load for Serve.
No permanent action toolbar. Mouse, splitters, context menus, keyboard
and settings remain original identity-bound. Model pane observes exact
snapshot/catalog/registration or explicitly related repository task,
requested/resolved route, actual device registration, elapsed stage and
last local terminal result. Cache hashing reports bytes read separately
from files authenticated using original descriptor/cancel checks.
DownloadSummary shared with Downloads, not a new task owner. Unknown
load percentages remain unknown. Metadata without weights identified.
Verification is not execution permission. A/B focused 85/0/3 and six
real PTY fixture groups, strict combined/TUI/Web Clippy; broad gate open.

### C: typed errors, operational logging and physical diagnosis

Core categories distinguish Malformed artifact, InvalidInput, Unsupported,
Limit, measured Resource (operation/required/available/scope), State,
Io. ServiceError preserves typed core or external parser/transport cause
and stable code/status. Native trusted local causal diagnostics bounded;
public response/browser default safe projection; opt-in trusted HTTP
error.details only under existing auth policy. No arbitrary raw prompt,
credential, path or native cause leak through Web wire.

Process-owned shared output/operational sink and original event
projection: one-off stdout primary data/stderr diagnostics/no implicit
state; interactive and standalone Web private XDG session JSONL; foreground
serve stderr, systemd journal. Four 4 MiB rotating segments/session, 16
closed sessions retained at startup, live locks preserved; explicit file
operator-owned retention, `ZEROGRAVITY_LOG_FILE`, `_FORMAT`, `_LEVEL`,
visible fallback/failed sink, final sync/join. UTC timestamps, correlation,
actual stages and coalesced progress. Ring of 128 is recent view only,
inspect previous files/journal directly, event gap reported. Not a lossless
audit or per-token logging. Sensitive generation/download/settings
diagnostic text can be suppressed. Old nonpersisted sessions unrecoverable.
No deployment/service enablement. C focused 75 passing Rust tests,
default full build, strict feature-specific Clippy, rebuilt Web, actual
process fixtures and native PTY; real cache verify 11 files,
1,769,917,190 bytes, 40 live samples, 39.585s; assembled incomplete.

Actual L5 C: original Qwen 0.8B with existing host-local CUDA13.5/
ROCm7.2.4 and matching loader, explicit CUDA RTX3060 SM86 successfully
ran 11 input/3 output and retired. HIP admission actual required
9,885,299,712 vs available 8,870,966,887 bytes. Unconfigured runtime
bindings failed. Old `target/ux11c-l5-launch.sh` is a run-local workaround,
not normal package. D improves this distinction at source and launch.

## 6. UX-11D interrupted/recovered implementation (read before edits)

### 6.1 Actual change set and intended ownership

Initial interrupted state contained staged new `nix/gpu-runtime.nix`
(38 lines) plus unstaged corrections to that same file (AM), all other
D implementation unstaged. Owning docs/CLI guide were subsequently
updated by the recovering session while this handoff inspected source.
Appendix D records exact observed index/worktree state, not permission
to stage or overwrite it. Keep unrelated `Cargo.toml` debug profile,
`.agents/plans/TODO.md` programmable-service queue line and untracked
`.agents/plans/programmable-service/` work intact. No root README or
lockfile change was observed. The other owner did sign D at ac35fb14 before this handoff closed;
its final corrected bytes are in Git. Reconcile against current HEAD,
not the earlier partial index or saved patch.

Shared cold classification: `crates/zerogravity-artifacts/src/cache/manifest.rs`
adds SourceLayout (weights/gguf/safetensors/configs/tokenizers counts,
role-bound suffix hints only) and single_gguf_refusal; cache mod exports it.
Control cache summary includes source_layout and derives has_weights.
Original `crates/zerogravity/src/prepare/source.rs` CachedGguf rejects
missing weight or incompatible format before ambiguous role checks;
authenticated reader and family/geometry remain final authorities.
`run_cli/source.rs` returns Local/Cached(SnapshotMetadata)/Missing
rather than reducing exact source to missing-or-not, binds exact
digest; no fallback to GGUF because original backend is not compiled.
`resident.rs` adds CachedRoute with OriginalQwen (cuda,hip), Gguf,
Refused (stable code/reason) and cached_route(digest, layout), shared
by canonical planner, TUI, Web. Exact approved original Qwen digest is
distinct from unknown original Safetensors, compiled route conditions;
canonical GGUF CPU currently one weight/config/tokenizer. Refusal
is a candidate-level structural observation, not content corruption.
Original Qwen27B CUDA not qualified. Mixed original GPU/GGUF serving,
multi-distinct original snapshots and unsupported physical/worker
constraints still explicitly refused. Preserve original cold
acquisition consent and exact immutable selected digest.

TUI library/controls/tui: shared per-source refusal/labels and filtered
execution choices; known structural refusals disable Load/Run/Load
for Serve consistently, preserve inspect/verify/cache actions.
Serve-not-compiled refusal. Web wire and library.jsx same per-source
layout, route, reason/code and execution choices; regenerated dist/app.js.
Backend-only candidate choices are not current physical admission.
Don't confuse inherited profile/Auto choice on a refused row with an
available execution action. Review actual browser and keyboard handler
guards, stale identity checks and any direct CLI/config route that can
bypass presentation. `tests/run_unified.rs` adds source-layout refusal
integration checks and existing fixture helpers.

`run_cli/qwen_source.rs`: exact-source candidate detection no longer
drops original source on CPU/Vulkan policy; direct original request
explicitly refuses. require_source_backend checks actual selected
NVIDIA ordinal 0/SM86, compiler environment and existing 5 GiB cold
CUDA fit; 27B CUDA unsupported. observe_selected_hip validates library
availability, runtime observation and selected exact physical PCI for
device 0; reuse in hip_budget. Native numerical profile requires HIP
or explicit refusal. Auto can choose another eligible route *before*
selection; does not retry after load/submission or silently change
arithmetic/device. If CUDA's only eligible route returns measured
resource bounds and HIP unusable, retain those bounds. When neither
eligible report both actual preflight reasons. Preserve held AMD
Renoir/gfx90c constraints, SM89 not inferred from CUDA compilation.
Do not relax memory admission to make a UI action green.

### 6.2 Actual recovered tests (not a new handoff execution)

Read the latest live handoff D narrative plus these run-local logs.
Earlier `ux11d-focused.log`, `ux11d-focused-retry.log` and
`ux11d-final-gate.log` include feature-specific dead-code failures
(CachedRoute and OriginalQwen in builds without its consumer). Later
source corrected cfg boundaries. Do not claim earlier failed runs green.
`ux11d-recovered-gate.log` explicitly records combined CLI 69/0/3,
cache transactions 18/0, compilation/build success. Later owning
handoff reports combined CPU frontend 70/0/3, run_unified 7/0/1 and
strict Clippy cache+UI/cache-only/CPU+serve/serve+cache; inspect exact
later log/terminal receipt as needed. `ux11d-lint-retry.log` explicitly
records full-feature CLI 72/0/3 and successful compile/check tails.
`ux11d-agent-cuda129-check.log` records compilation with pinned CUDA
12.9 bindings (26.11s); compilation is not packaged runtime execution.
`ux11d-frontend-process.log` terminal success (job
9119faec-bb0b-4483-91f2-126ebe03ba01): six PTY groups
(shell/settings, appearance, mouse/splitter, controls, editor, compact
ergonomics), actual Web settings/control HTTP, private JSONL and
safe projection. Assets rebuilt/tested per owning docs. Revalidate
current source after any subsequent changes; full assembled gate
outstanding. No test counts imply physical support.

### 6.3 Actual source/route and physical results, L5

Both independent recovered process runners completed successfully:
`target/ux11d-l5-repro.py` / `target/ux11d-l5-repro.log`
(job 2631af5e-85f4-4612-af04-c001104aaa6d, exit0, elapsed254.399s)
and `target/ux11d-agent-validation.py` / `target/ux11d-agent-actual.log`
(job 52b69051-ff1b-4cd2-88a6-2a4f10987ee0, exit0, elapsed255.407s).
These were still running at initial handoff inspection; terminal
receipts and logs were subsequently read, both `RETIRED configured`.
No additional reproduction initiated by this documentation turn.

Approved cached source identities:
- Qwen3.5 0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c.
- Gemma metadata-only 4cd7a8f5318b5169b9671048d55ed18472639cce65ce0b15e6a87675f2402bb8.
- Gemma complete original ba32b7693d0f7dcbdf4f00f94d13bd61c838e2d7a927f1879817cd5e74fca8b1.

Actual plain full-feature process: metadata-only Gemma 400
unsupported_source_route, no weights; full Gemma 400 same code but
original Safetensors require a supported original-source route, not GGUF.
Original Qwen explicit CPU refuses; explicit CUDA PCI 0000:01:00.0
no usable runtime/driver binding; HIP PCI 0000:05:00.0 libraries
unavailable; Auto now reports both preflight failures instead of choosing
unusable HIP. All no registration, matching source-layout/per-source
choices and local causal diagnostics, no private causes in browser result.
Actual configured host-local SDKs (CUDA13.5/CCCL/NVRTC/cuBLAS,
ROCm7.2.4/rocBLAS and matching glibc2.44 loader) separate from flake:
HIP reached real admission, status503/resource_exhausted, required
9,885,299,712 bytes vs available 8,870,966,887 bytes; elapsed82.978s.
Do not conflate HIP allocatable pool with physical DRM VRAM. No model
published. Auto selected CUDA device0, original Qwen 0.8B real generation
11 prompt /3 completion / length finish, 1 published registration,
elapsed165.007s and independent165.874s (debug cold run; not performance).
Original unload, joined host retirement, zero retained owners per
runners. No CUDA compute app/KFD owner at later inspection. These tests
qualify the host-local current implementation, NOT pinned installed
Nix package. Exact earlier user's failing process cannot be reconstructed.

Retained run-local builds `target/ux11d-native-executable`,
`target/ux11d-agent-full`; `target/ux11d-l5-launch.sh` exists.
Inspect wrapper path/identity before giving operator command; it is a
temporary host-specific aid and not a release artifact. Don't overwrite
the user's existing installed app/service or claim an ordinary packaged
fix from this host-local success.

## 7. Native Nix package: current contract, blocker and completion

Cargo already has sane full production default features. Existing Nix
default used portable CPU profile. Interrupted D changes:
- nix/default.nix imports unfree GPU pkgs only for x86_64-linux full
  package/runtime; default/zerogravity/deps/app select full on that
  platform, separate portable attr and portable cross/releases/checks.
  gpu-runtime-headers attr and native-package check. Non-x86 systems
  remain portable. No change to kernel-driver ownership.
- nix/native.nix optional runtime argument; full Cargo defaults
  (--locked --offline -p zerogravity-cli --bin zerogravity), runtime
  CUDARC_CUDA_VERSION in common args (both dependency and final
  derivations), wrapper via makeWrapper postInstall and env-cleared
  --version smoke. Portable path retains workspace.cliArgs.
- new nix/gpu-runtime.nix shared pinned packages CUDA cudart/NVRTC/
  CCCL/cuBLAS, ROCm CLR/rocBLAS/runtime/device libs, Vulkan loader,
  compiler runtime, host /run/opengl-driver/lib. Nix immutable
  CUDA/CCCL header view via existing script, CUDA_PATH/HIP_PATH/
  ROCM_HOME/ROCM_PATH/HIP_DEVICE_LIB_PATH; wrapper defaults and loader/
  compiler paths, dev shell hook, pinned cudarc version. The initial staged first
  version was incomplete; the final signed D commit includes formatting,
  sourceRoot path expression, version and hook corrections. Verify the
  signed bytes; do not restore the earlier staged version. No hard-coded host-local SDK
  store paths in production. nix/dev.nix reuses runtime; dev-only
  nvcc/hipblas/hipblaslt and source probes remain dev-only. flake.nix
  description updated. Read actual source and evaluate, don't reconstruct.

Actual evaluated `target/ux11d-package-contract2.json`: cudaVersion12090,
native drv /nix/store/0afhndp79i7ra9idn0y9p4y0ndjjyhj0-zerogravity-0.1.0.drv,
portable drv /nix/store/1rn37m67j4ffcrg646ldvyxwb0g7adx4-zerogravity-0.1.0.drv,
headers /nix/store/nvacdc6ray552vf0l1ccc183nf8bz2hf-zerogravity-cuda-headers.
Runtime pinned CUDA12.9/ROCm7.2.3, not the locally validated 13.5/7.2.4.
Those paths are historical evaluated derivations, not verified installed
outputs. `ux11d-runtime-eval2.json`, `ux11d-runtime-evaluated.json`,
`ux11d-nix-full-eval.log`, `ux11d-nix-dry-run.log` and
`ux11d-nix-build.log` retain actual evaluation/attempts.
Offline/no-substitution build planned 3457 derivations incl. bootstrap
source chain; GNU Savannah config.sub fetch HTTP502 retries in log.
Owning D notes say prior own acquisition attempt cancelled. Distinct
dry-run with substitutions planned 526 builds and 539 fetch paths
(4.4 GiB download/5.8 GiB unpacked). Do not conflate these two plans,
or presume all missing closure will build from source or fit.
Revalidate actual authorized Nix state, locked flake input and available
disk/memory. Do not change pins, disable TLS/signatures, use a local
developer launcher as production, silently pull model/SDK, modify
system/user profile or deploy. Earlier permission to restore exact
vLLM closure on X2 is not blanket new SDK acquisition permission.
If required pinned package realization needs additional acquisition,
explain exact closure and request explicit authorization; continue
independent ready work. Use normal pinned Nix path with trusted cache
where approved. Keep portable builds cross-platform and no mandatory
GPU closure for portable release.

Completion criteria: reviewed clean source contracts, focused tests and
full assembled gate; actual native package realization and wrapped
startup (without dev shell or inherited SDK vars), installed-package
device inventory, actual approved cached original small-model CUDA
and truthful Auto/HIP admission on L5 if hardware/owner safe; portable
CPU and cross feature boundary still pass. Distinguish build artifact,
cold device eligibility, model source support, measured resource
admission, actual generation and clean retirement. If pinned closure
blocked, record bounded source checkpoint and remaining package
qualification honestly; don't mark full D complete from evaluation or
the successful host-local test. No new package download authorized
by this handoff.

## 8. Performance state to resume after UX

Pinned X2 optimized vLLM0.33.0+rocm72 restored at 56e0aed3 with exact
locked Nix inputs, signed cache archives (2.42 GB remaining, eight
verified compressed hashes and dependency-ordered Nix imports; no
signature bypass). GC root `target/p3a-vllm-rocm`, realized
/nix/store/fj4ixqrcw77mqi2wqqjkw1f1gxd6dkba-zerogravity-vllm-rocm;
separate prepared `target/p3a-vllm-validation-cache`. ROCm gfx1151
Radeon 8060S 96 GiB, actual BF16 GEMM and original 0.8B/2B/27B C1/C8
HTTP, all81 requests exact expected IDs/usage, retired. Standalone
vLLM medians 53.59/214.71, 36.33/141.58, 3.80/13.48 tok/s (C1/C8),
not fresh paired comparisons. See baseline/handoff for full commands
and artifacts. Recheck current GC root and physical owners.

P3B: native HIP V2 shared cold admitted compact greedy arena; finite
widened-BF16 exact numeric tie and 12-byte private token packet vs
993280-byte vocabulary readback, committed-root device-fed resident
embedding. Source/reference profiles retained; actual 0.8B singleton
and aligned cohort full-logit differential, exact token/value bits,
stale/foreign refusal, public all three C1/C8 and retirement.
HIP aligned frontier remains separate from readout capability. Actual
native sampler counter, no second scheduler. Owned comparator bug:
old 300ms SIGTERM grace killed vLLM prematurely, rejected sample;
c0440c15 honors configured foreground interval while strict retirement
remains. Fresh 0.8B pre-region ABBA C1 24.1796 vs 65.21545, C8
42.62495 vs 226.56605 (native/vLLM tok/s);64 exact timed requests.
Full gate then outstanding (lint corrected; interrupted retry).

P3C: source-exact native direct/residual RMS region two launches,
guarded normal FP32 + exact fallback and original cascade/BF16/gamma
ordering, shared scratch/cold catalogue and flattened GDN gate.
Rejected scalar-only fusion selectors remain dormant. Actual physical
RMS differential exact output/residual bits (width128/256/1024/2048/5120,
up to129 groups, invalid input refused). Original 0.8B/2B native A/B
same configured24GiB, active8/cohort auto, context1024, prompt47,
3 and16 output, warmup+three timed waves per cell. 216 measured requests/
2052 generated tokens exact old/new sequences/usage and clean retirement.
See full baseline for latency and dispatches.

| model | workload | before tok/s | after tok/s |
|---|---|---:|---:|
|0.8B|C1 output3|23.3372|26.2245|
|0.8B|C8 output3|43.2131|51.8365|
|0.8B|C1 output16|33.7680|36.1097|
|0.8B|C8 output16|87.0618|95.5494|
|2B|C1 output3|10.5284|11.0995|
|2B|C8 output3|30.7837|35.3980|
|2B|C1 output16|12.9543|13.1619|
|2B|C8 output16|53.6712|56.9583|

Short C8 dispatches 55923→27369, substantial prefill benefit, modest
cached decode benefit. Actual pre-region 2B paired C1 10.53485/
40.1755, C8 30.67695/144.6099, 64 exact timed requests. Post-region
27B C8 paired 75GiB 5.8652/13.51425 (~43.4%), wave p95 TTFT
3015.83/1223.20ms,32 exact timed requests/four owned ABBA retirements.
Not a controlled 27B A/B or independent full numerical/state/SLO parity.
Fresh 27B C1 open. P3C assembled 1785/0/97 (237 suites) then 1200s
timeout in serving-only rebuild after cache/shared CPU preparation.
Later A/B/C/D focused passes not a completed assembled gate. Continue
remaining assembled checks with actual final source, no redundant
accepted physical tests. Preserve actual isolation.

**P3D** re-localize post-region real costs: temporal/recurrent GDN,
attention and projection compute/dispatch, then paged/hybrid KV, prefix
and COW sharing, ragged refill/regroup. Use measured device timing and
wall time, exact committed-root semantics. No replay of losing direct
recurrent selectors, scalar-only RMS fusions or previous failed
provider kernels absent materially new evidence. Existing reusable
primitives retained in prior handoff/current baseline and owning TODOs.
Do not reopen broad performance until UX user priority reconciled.

## 9. Other open design directions and ownership

The project owner has separately proposed **"ZeroGravity — The fully
programmable, blazingly fast inference stack."** The new
`.agents/plans/programmable-service/` directory belongs to @pvl,
proposed design only; current shared queue change is unrelated to D.
Read its actual README, TODO and COMPOSITION_AND_ADAPTIVE_EXECUTION.md
when that work is promoted. Native typed reusable service/SDK and MCP
adapter, actual task pipeline/model definition and deep semantic-to-kernel
chain/fusion provenance, finite experiment/revision lifecycle,
observations and adaptive execution. Agents decide; prepared native
code performs inference. No LLM/network/JSON/global dispatch on token
hot path, no second IR/scheduler. Preserve same original Runtime,
StateRoot and arbiter. This is a proposed redesign, NOT implemented,
not an instruction to derail D or measured P3D. Keep these untracked
files and queue line untouched, do not stage, amend, or infer promotion.
Earlier design audit referred to a dirty C checkout; reconcile it when
that independent work begins.

Other pending generalizations and explicit holds are in the original
owner plans. Appendix C inventories them and unchecked markers.
Not every historical unchecked item is a current action; ordered plan,
user promotions and owner scopes remain authoritative.

## 10. Build, test, host and Git procedure

1. On L5 inspect HEAD/tracking ref, exact staged and unstaged diff,
   untracked paths, single checkout, durable job list/status and physical
   resource owners, memory/disk. Do not assume a prior agent's job has
   stopped. Never kill/ack another owner's work. Preserve user changes;
   coordinate before editing shared source. Source-author only L5.
2. Read relevant current source/owner specs and actual logs. Validate
   failed/interrupted scope separately. No repeated old source patch.
3. Locked/offline Cargo, `PYTHONDONTWRITEBYTECODE=1`, Python -B; use up
   to eight Cargo jobs according to actual resource availability, runtime
   thread limit separate. For required isolated assembled gate:
   ```bash
   CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
   bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
     python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
   ```
   Use bwrap prefix when the connector outer sandbox shares networking.
   The harness requires separate loopback-only netns and no inherited
   sockets; never bypass it. Use existing isolation/loopback helper
   for actual private HTTP/PTY fixture needs. Keep logs under ignored
   target/; no overgranular repeat gates. Account for actual host memory,
   disk, compiler pressure and avoid duplicate builds.
4. D focused: original artifact/cache tests; actual run_unified source
   refusal integration, combined CPU/TUI/Web/serve/acquisition and full
   default, strict Clippy independently gated cache/CPU/serve/TUI/Web/
   no-default as relevant. Web npm test/build offline cached deps,
   actual Web shell + six PTY fixtures; unchanged C process logs
   regression. Verify no UI path grants admission from metadata.
   Nix parse/eval/portable contract not physical package qualification.
5. Actual GPU tests need existing source/toolkit and exact device,
   original runtime/retirement. Observe before/after owner/resource
   state, avoid unrelated loads. If X2/A1 needed use verified incremental
   Git bundle from exact authorized L5 commit, hash and prerequisite
   verification, clean fast-forward only on execution host. Don't
   author source there. Never assume exclusive KFD ownership. Actual
   source/version and numerical acceptance limits are necessary;
   test ordinals and arbitrary captured evidence are not product names.
6. Verify changed paths and all owner docs before staging. Existing
   staged runtime file is an interrupted D owner artifact, not consent
   to sweep the index. Once ownership reconciled, stage explicit D paths
   with final corrected bytes and corresponding docs, sign. Do not
   include unrelated Cargo.toml/programmable-service/queue. Root README
   unchanged. No push/tag/publish/deploy. Report exact commit(s), tests,
   actual limitations, uncommitted/active ownership and next larger unit.
7. This handoff writes only new docs. Leave shared CURRENT_HANDOFF,
   README/TODO and existing staged work to the recovering implementation
   owner. Add/refresh navigation pointers when that owner reconciles
   the next signed checkpoint; no duplicate authoritative task ledger.

## 11. Immediate next coherent unit

Revalidate and finish outstanding UX-11D qualification. D source
landed at ac35fb14. First reconcile actual HEAD, working set and
job statuses with Appendix D and the latest live handoff; do not
repeat the source implementation unless a concrete defect is found. Do not restart passing
Auto/CUDA, HIP-refusal and frontend tests without changed-consumer reason.
Review structural vs physical eligibility, explicit CPU/Vulkan refusal
for original Qwen, exact PCI/compiled backend/runtime/quality policy,
no fallback after selection, safe failures through original owners.
Complete native package realization and ordinary wrapped consumer
if existing approved closure permits; otherwise explicitly bound and
record acquisition blocker, do not silently download/re-pin or claim
installed success. Validate portable/default build distinction, actual
physical retirement, complete assembled qualification. Preserve
other owner work. Commit only a new coherent verified slice or completion documentation
when warranted; the signed D source checkpoint already exists. If package is blocked, don't stall indefinitely: move
independent ready work per user priority while keeping D's remaining
package acceptance open, and ask explicit permission for needed
acquisition. Then P3D according to §8 and ordered plan.

## 12. Complete design/history navigation

Previous comprehensive handoffs retained in .agents/docs. The OA-7D
pack is the latest complete predecessor: §§0–13, Appendix A engineering
inventory, B open checklist, C complete reachable Git ledger, D all
post-OA-4B landing narratives/deltas, E complete prior main body and
historical chain, F interrupted OA-7E capture. This pack extends it
without duplicating megabytes of earlier archives. All earlier packs
and original specifications remain accessible, including original
master and prior-art/research. See Appendix C for live inventory and
open marker snapshot; read entire relevant owning file, not just marker.

- Original design: VISION_SCOPE_AND_PRINCIPLES.md, MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md,
  .agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md, docs/ENGINEERING_SPECIFICATION.md.
- Source/semantic: FORMATS_QUANTIZATION_AND_LOADING.md, MODEL_SEMANTICS_AND_COMPATIBILITY.md,
  COMPOSITION_AND_EXTENSION_CONTRACTS.md, DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md,
  VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md,
  .agents/plans/{IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC,MODEL_ACQUISITION_IMPLEMENTATION_SPEC}.md.
- Architecture: SEMANTIC_IR_AND_COMPILER.md, INVARIANTS_AND_FAILURE_SEMANTICS.md,
  ASYNC_RESOURCE_COMMAND_IR.md, MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md,
  pipeline-composition/{REGIONS_AND_PROFILES,SHARED_EXECUTION_ARCHITECTURE,
  STRUCTURE_AND_NAMING,PROFILE_POLICY_AND_COMPONENT_REUSE,FORMATS}.md;
  fabric-vnext and fabric-vnext-transition contracts/TODOs.
- Physical/state: ENGINE_CORE_EXECUTION_AND_PROTOCOL.md,
  STATE_CACHE_AND_TRANSACTIONS.md, MEMORY_RESIDENCY_AND_IO.md,
  UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md,
  GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md,
  memory-and-streaming TODO.
- Math/quality/performance: OPERATOR_AND_FUSION_CATALOG.md,
  DEVICE_KERNEL_AND_CODEGEN.md, COST_MODEL_AND_AUTOTUNING.md,
  NUMERICS_QUALITY_AND_BENCHMARKS.md, numerics-and-context/CORRECTNESS_POLICY.md,
  CURRENT_BASELINE.md, cpu-gpu-optimization owner TODO and parity plan,
  EXPERIMENT_PROGRAM.md. Keep prior selected/rejected consumers distinct.
- Scheduling/API: SCHEDULER_BATCHING_AND_SPECULATION.md,
  MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md,
  JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md,
  serving-and-speculation/{BATCHING_AND_PAGED_STATE,FUSED_GPU_BATCHING,
  NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING,BENCHMARK_CAMPAIGN_2026-10-27,TODO}.md.
- Product/release: ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md,
  RUNTIME_SERVING_AND_UX.md, cli-ux, CLI-device routing and platform/release
  TODO, docs/CLI.md, docs/OPENAI.md, RELEASE_ACCEPTANCE_GATES.md,
  INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md, RUST_WORKSPACE_AND_ENGINEERING.md,
  SECURITY_AND_RELIABILITY.md, REQUIREMENTS_AND_TEST_TRACEABILITY.md.
- Multimodal/distributed: UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md,
  REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md,
  NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md,
  DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md,
  REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md and their TODOs.
- Separately owned proposed programmable service/MCP composition plan:
  read actual documents when promoted, not an active D instruction.

## 13. Starting prompt

Use the companion [NEXT_AGENT_2026-11-28_UX11D.md](NEXT_AGENT_2026-11-28_UX11D.md)
as the complete copy/paste starting prompt. The appendices below retain
the evidence/navigation needed for a new context window.


## Appendix A — complete committed post-OA-7D landing narratives

Source: exact committed CURRENT_HANDOFF.md at UX-11D ac35fb14b8dcc059deeede24cecba8712decf9da. Historical prose and next steps below are superseded by §§0–13 and live source.

### Current checkpoint — UX-11D source eligibility and native package (28 Nov)

Recovered interrupted D work on L5 main, including owned staged runtime
module. Preserve unrelated Cargo.toml and programmable-service planning.
Canonical planner and both control clients share declared source layout
and exact approved-source classification. Missing weights and unknown
original Safetensors get source-route refusal instead of misleading
GGUF role corruption. Model-specific choices reflect compiled candidate
routes, not an admission permit; native menu/keyboard and Web follow
the same structural refusal. Actual loader authenticates independently.
Original CUDA checks real driver/compiler binding and memory; HIP
checks runtime and exact physical device 0 before selection. Auto
reports unavailable alternatives, preserves measured bounds, and
does not silently change route after selection. Native numerical policy
requires ROCm. Existing public backend-not-compiled code preserved.

Nix x86-64 Linux default now selects full Cargo defaults; portable
CPU and cross releases remain separate. Shared gpu-runtime module
defines immutable CUDA/CCCL headers, HIP device libs, library and
compiler paths, runtime wrapper and GPU dev shell. Cudarc build SDK
version follows pinned CUDA (12090). Evaluated actual native/portable
derivations and wrapper contract. Not a realized native package:
pinned CUDA12.9/ROCm7.2.3 and build closure unavailable on L5, offline
plan required 3457 derivations; own acquisition attempt cancelled.
Do not change flake.lock, host drivers, installed app or services.
Host-local validation uses existing CUDA13.5/ROCm7.2.4, separate from
the pinned package. Run-local launcher target/ux11d-l5-launch.sh
targets retained full build, not a packaged install.

Recovered focused validation: cache transactions 18/0; final combined
CPU frontend 70/0/3, run_unified 7/0/1 (actual CPU equivalence and
source refusal included). Final full-feature CLI 72/0/3. Strict
Clippy full defaults and cache+UI, cache-only, CPU+serve, serve+cache
passed after feature-variant correction. Actual Web HTTP and native
PTY shell/settings/appearance/mouse/controls/editor/ergonomics pass;
Web assets rebuilt/tested. Nix eval, format and diff checks pass.
Logs target/ux11d-recovered-gate.log, ux11d-final-gate.log,
ux11d-lint-retry.log, ux11d-frontend-process.log, package-contract2.json.
Full assembled project gate remains open.

Actual L5 control-host reproduction: exact cached metadata Gemma
4cd7a8f5 and full Gemma ba32b769 refused with unsupported_source_route
and distinct missing-weight/original-format causes. All three GPU
policy attempts without runtime environment refused before load;
Auto reports both unavailable bindings instead of choosing unusable
HIP. Model inventory execution choices agree. Configured HIP reaches
actual capacity refusal 503 resource_exhausted, required 9885299712,
available 8870966887, no published model. Configured Auto then selected
CUDA device 0 on L5 RTX3060, loaded original Qwen 0.8B d7c7bf56,
11 input +3 actual output tokens, length finish (165.007s cold debug
run, not performance evidence). Original unload and joined host
retirement; final NVIDIA37MiB/idle, no compute/KFD owner. Actual
inventory and both host lifecycles passed (target/ux11d-l5-repro.log).
Use bash target/ux11d-l5-launch.sh --offline for the retained local
full-feature executable and existing toolkits. Not an installed package.

Remaining: pinned package realization/ordinary packaged physical
qualification, full assembled gate, then P3D measured temporal/GDN
and attention regions. Do not repeat accepted local canaries just
because the pinned package closure is missing.

### Current checkpoint — UX-11C operational logging and L5 reproduction (28 Nov)

Source-authoring only L5, one persistent main checkout. Preserve unrelated
Cargo.toml debug profile and root README. User requested live logs,
actual error causes and L5 failure diagnosis before more optimization.
C extends original control/runtime owners, not a second action system.
A/B and accepted P3C evidence below remain valid. New `output/operational`
process sink and shared bounded ring: command stderr (no implicit file),
private XDG interactive/standalone Web JSONL session, foreground serve
plain timestamped stderr suitable for existing systemd journal. Explicit
`ZEROGRAVITY_LOG_FILE`, `_FORMAT`, `_LEVEL`; four 4 MiB segments/session,
retain 16 closed sessions on startup, preserve live sessions via locks,
private permissions, visible sink failure, flush/live and sync/retire.
Explicit file retention operator-owned. No deployment. Native Logs shows
current path, UTC time, stage, elapsed and bounded local causes; Web only
safe fields, rebuilt assets. Prior sessions inspected via files/journal,
not historical in-app browser. Transient runtime stream reports gaps;
not lossless audit, no per-token logging or private response contents.
Generation/download/settings failures can suppress raw causes to avoid
sensitive input. Local third-party diagnostics bounded/sanitized, not
universal secret recognition. Preserve original `ServiceError` through
action worker, core and external origins, resource byte fields, parser
and spawn causes; safe public projection retained. Route observation
before cold capacity checks, actual loaded placement from registration.
Serve consumes owner events without UI; joined retirement retained.
NixOS module stale description corrected, existing policy unchanged.

Actual full-feature L5 debug CLI reproduction, original cached model
sources and isolated config/state, 1024 context, 3 output, one worker and
active request. Plain Gemma metadata-only 4cd7a8f5 missing required roles;
full ba32b769 ambiguous roles in current GGUF-oriented route (not proof
of corrupt original Safetensors). Plain CUDA had no bound eligible CUDA
device, Auto selected HIP then unavailable, explicit HIP unavailable.
With existing Nix glibc2.44 loader, CUDA13.5/CCCL/NVRTC/cuBLAS and ROCm7.2.4/
rocBLAS, HIP PCI 0000:05:00.0 real fixed-workspace/native/root admission
503 `resource_exhausted`, exact required 9,885,299,712 bytes vs available
8,870,966,887 bytes (84.393s). Do not equate HIP available pool with DRM
VRAM alone. Configured CUDA PCI 0000:01:00.0 RTX3060 SM86 loaded original
Qwen0.8B d7c7bf56 and actual 11 input +3 output tokens, length finish;
164.650s cold debug run (not performance evidence), original unload and
clean process/device retirement. No model downloads/weight changes.
Old failing process environment not recovered: these are comparable
current reproductions. Run-local existing-store-path workaround
`bash target/ux11c-l5-launch.sh --offline` passes device list; not a
stable packaged fix or installed service. Launcher retains the validated
full binary in its run-local configured directory independently of
feature-specific Cargo output; rechecked CUDA physical binding.
Logs `target/ux11c-l5-repro.log`
and run-local XDG state. No user shell/profile/install changes.

Focused validation: final 69 CLI unit passed/0 failed/3 ignored; engine
error tests 4/0 and control event test 1/0. Strict Clippy default full
feature, TUI/Web/serve/no-default and combined frontend/CPU/cache/
acquisition/serve; default CLI build passed; npm tests/build assets,
Nix parse and Rust fmt/diff checks passed. Early compile/lint errors
corrected, not claimed passing attempts. Real process fixture one-off
JSON purity/no state, private file/mode/threshold, fallback, actual CPU
listener HTTP failure on live stderr, safe Web log projection, control
settings lifecycle and joined retirement passed. Native PTY shell and
settings pass. Original cache verification 1,769,917,190 bytes, 11/11
files, 40 samples while running, exact monotonic terminal totals in
39.585s. Final logs `target/ux11c-close-gate.log`,
`target/ux11c-acceptance.log`, `target/ux11c-full-build-retry.log`,
`target/ux11c-process-tests.log`, `target/ux11c-close-process.log`.
Process regression fixture is wired into assembled checks and its exact
CPU+serve integration invocation passed 1/0 (`target/ux11c-regression.log`).
Architecture checker and its self-test passed. Additional broader GPU
feature gate stopped at checkpoint boundary during HIP compilation;
full assembled gate remains open. No new physical parity claim.

Next UX-11D: source/route-aware eligibility and precise actionable
refusal across menu/keyboard/Web and planner. Distinguish absent weights
from valid unsupported original family, compiled backend from real
SDK/device binding and memory admission. Durable Nix/default launch
runtime environment using existing pinned dependencies, no hard-coded
host paths in product, no implicit downloads or deployment. Actual HIP
capacity constraint must not be relaxed to hide error. No mandatory
verification before original authenticating load. Retain current typed
failure boundaries, audit remaining lossy upstream conversions where
needed. Finish assembled gate; then return to measured P3D.

### Prior checkpoint — UX-11A/B explicit search and model tasks (28 Nov)

User interrupts P3C to improve native UX before further optimization.
Only source-authoring L5. Existing unrelated Cargo.toml debug profile
preserved. Root README unchanged. A/B changes in CLI control_host
progress/action/worker, native view/library/model_tasks, original
artifact cache verification and ControlPlane. Wide rail brand/profile,
no separate title bar/Navigation text; narrow compact Nav retained.
s/Ctrl-F/click focuses local search; Esc/Enter/Tab leaves filter intact,
Ctrl-U clears, bare 1–9 switches views outside search, Alt+s Loads
for Serve. Progress observation is separate from stable action scopes.
Exact snapshot/known catalog/registration mapping, related pulls
explicitly related; original download observation, actual hashed bytes
vs authenticated files, monotonic bounded sampling. Actual loaded
device from runtime, requested/selected backend as cold observation,
no fabricated percentage. One most recent matching terminal result
retained locally (not historical log); native error text bounded,
never exposed by browser wire. No changed model eligibility. The 30.71
MiB Gemma snapshot 4cd7a8f5 has no weights role; full Gemma snapshot
ba32b769 is distinct. Old action log ring lacked actual errors and
is process-local; earlier GPU failures not recovered. L5 observed
SM86 RTX3060 laptop 6GiB, AMD DRM 4GiB; debug executable inspected
before this build lacked GPU features, not proof of user's failing binary.

Focused CLI binary and cache transaction tests 85 passed/0 failed/
3 ignored; strict Clippy combined frontend/CPU/cache/acquisition/serve,
TUI-only and Web-only passed; debug CLI built. Actual private-loopback
PTY shell+settings, appearance, mouse, controls, editor and compact
ergonomics pass (updated explicit focus and geometry assertions).
Logs target/ux11ab-final-check.log, ux11ab-pty-{shell,appearance,mouse,ergonomics}.log,
ux11ab-pty-editor-retry.log and ux11ab-pty-controls-final.log.
No physical GPU loading qualification or full assembled gate rerun.
Next **UX-11C** typed causal chain through original error owners and
timestamped stage/progress/error logs, with native/private vs public
projection. User explicitly requires live durable logging: original
host ring is in-memory only (128 entries); one-off reporter already
uses stderr, NixOS unit already routes both streams to journal, no
shared durable host event sink exists. Interactive host defaults to
private XDG session log; one-off diagnostics stay stderr; foreground/
service emits continuous journal-friendly stderr, explicit file override,
bounded retention, no duplicate mandatory service file. One shared
event contract with actual stage, typed errors and safe public
projection; independent of clients. Detailed contract in UX follow-up
design, not implemented yet. Reproduce exact L5 failures, then D
action/refusal guidance. See owning UX follow-up design and CLI-device TODO.
P3C performance resume remains below.

### Prior checkpoint — P3C native row regions (28 Nov)

Signed source 54b2c910 on L5, exact incremental bundle to X2.
Keep unrelated unstaged Cargo.toml on L5. Native V2 now lowers complete
direct/residual RMS rows into one original cascade/inverse kernel plus
the retained normalization/gamma/store tail. Guarded normal FP32
add/product with the existing exact fallback; same source reduction
order, BF16 casts, gamma and finite-status semantics. No changed
numerical profile or new runtime; reuse original resident scratch,
cold catalogue, flight and validation. The prior exact staged
reference path and dormant scalar/tail primitives remain available.
GDN's post-normalization gate uses one actual flattened token-row
launch, sharing the original per-element activation helper.

Physical HIP operator differential (region_matches_staged_rms_on_hip)
passes in 7.19s: exact output and residual bits for source widths
128/256/1024/2048/5120, up to 129 independent groups, signed zeros,
tiny/subnormal values, gamma modes and invalid-input status.
X2 offline release build passed (37s); focused GPU test compiled and
ran. L5 HIP CLI/SDK compile and strict default production Clippy pass.
The first standalone GPU test check timed out compiling dependencies;
the actual release test build and differential resolved that attempt.

Public native A/B: retained pre-region executable f79dce28 vs current
54b2c910, same 24GiB configured envelope, active8/cohort auto,
context1024, max-output16, raw47-token prompt. Warm-up then three
timed waves per C1/C8 and 3/16 output tokens. All 216 measured
requests / 2052 generated tokens exact old/new sequences and usage,
actual cohort/publication counters, all four owned servers retired.
See CURRENT_BASELINE for median rates and dispatches. No large
decode-wide parity claim. Short C8 improves 0.8B 43.21->51.84 (+20%),
2B 30.78->35.40 (+15%), dispatches 55,923->27,369. Longer C8 0.8B
87.06->95.55, 2B 53.67->56.96. Keep the measured native region.
X2 target/p3c-physical-region.log, p3c-ab.log and p3c-{base,new}-{08,2b}/.

Fresh 2B owned paired baseline before region optimization completed:
f79dce28 native, pinned vLLM, authenticated original source/tokenizer,
eight fresh processes ABBA per C1/C8, 64 requests exact response IDs,
text, usage/finish and accepted shutdown. C1 10.53485/40.1755,
C8 30.67695/144.6099 native/vLLM tok/s. Idle VRAM274452480.
X2 target/p3c-paired-2b.log and p3b-paired-2b/comparison.json.
Fresh 27B C8 owned ABBA at current 54b2c910 (not a native A/B):
same authenticated original snapshot/tokenizer, pinned vLLM,
configured 75GiB, active8/cohort auto, context1024, raw47+3.
Four fresh providers, 32 measured requests, exact response-bound
IDs/text/usage/finish, all accepted shutdowns and joined retirement.
Native samples 5.8759/5.8545, vLLM 13.5432/13.4853 output tok/s;
medians 5.8652/13.51425 (43.4%). Median wave p95 TTFT
3015.83/1223.20ms. Caller-supplied source attestation matched;
no independent numerical/state equivalence or SLO-goodput claim.
X2 target/p3c-paired-27b-c8/comparison.json, 563.6s owned campaign,
idle VRAM274452480, GPU busy0 and no KFD process. Fresh 27B C1
paired cell remains open; prioritize C8 to qualify the new region
on the large geometry within this checkpoint.
Assembled gate (target/p3c-assembled.log) ran to its 1200s
command timeout. Formatting, architecture, HIP/Vulkan/CUDA feature
boundaries, strict production/CPU Clippy, CPU workspace tests,
minimal feature variants, local cache transactions, source-only
reference/report tests and HTTP-free cache/shared CPU preparation
completed. 237 completed Rust suites, 1785 passed/0 failed/97
ignored. Cargo rebuilds and a build-directory lock wait consumed
the window; stopped during the serving-only rebuild, not a reported
test failure. Full assembled gate remains outstanding; do not repeat
physical or completed benchmark work to clear it.

Next measured focus: native temporal/recurrent GDN and attention
regions; first re-localize remaining actual prefill/decode costs
on X2 after the row-region change. Keep private state ownership,
source quality and numerical contracts. Do not retry the rejected
scalar-only fusion selectors or conclude parity from dispatch counts.
Consider reusable exact BF16-domain nonlinear evaluation and
device-native multi-row products where measured costs justify them.

### Prior checkpoint — P3B native HIP compact token feedback (28 Nov)

Signed native source f79dce28, exact bundle transfer to X2 (clean main).
L5 source only; preserve unrelated unstaged Cargo.toml debug profile.
Native V2 (HipRocBlasBf16MixedV2) now performs greedy selection within
the original resident flight for singleton and aligned 2/4/8 cohorts.
One shared cold reduction arena (admitted and compiled), original
private 12-byte token/status packet, checked BF16-widened finite
values and numeric first-tie semantics, original root/receipt
publication. The next embedding gathers directly from the verified
resident BF16 matrix using the committed device packet, checking
actual token ID against the bound invocation. No host vocabulary
readback or separate token-ID buffer upload in the steady greedy
loop (the bound invocation ID remains a validation scalar). Existing full-logit reference/diagnostic paths retained.
HIP decode frontier compatibility stays aligned; independent of
compact readout. Existing CUDA sampler and root ownership reused.
Native sampler stages reported through existing fused_sampler counter.

HIP CLI/SDK compilation passed. X2 actual original 0.8B differential
(native_hip_compact_feedback_matches_full_readout, 22.04s) passes:
singleton and two-row aligned cohort compact IDs/value bits equal
full-logit oracle, 12-byte readbacks, foreign/stale committed packets
refused, original root publication and retirement. All original
0.8B/2B/27B public 47+3 C1/C8 canaries pass at configured envelopes
24/24/75GiB; actual width8 cohorts and twelve sampler stages each
C8 wave, exact IDs and 47/3/50 usage, no active/failed owners after
settle. Standalone rates 23.2965/42.5450, 10.5066/30.4600,
2.2104/5.2262 output tok/s. Prior 27B C8 absent. Physical device
returns to idle allocation after the joined processes exit.
X2 target/p3b-physical-differential.log, p3b-public.log and
p3b-public-{08,2b,27b}/. Do not treat these narrow canaries as
paired performance or sustained-generation parity.

Owned comparator exposed a real lifecycle issue: prior hardcoded
300ms foreground SIGTERM grace escalated vLLM shutdown to SIGKILL
despite the configured 60s interval. First paired sample correctly
rejected, original processes and GPU allocation retired. Signed
c0440c15 uses the specified bounded foreground grace, keeps short
auxiliary-command cleanup and the original strict exit/evidence
criteria. Delayed-SIGTERM and full source-free lifecycle/comparator
self-tests pass (20s). First assembled gate stopped on a new strict
Clippy then/then_some lint after feature compilation; signed
4f148fed applies the behavior-identical fix. Retry passed the preceding
HIP/Vulkan/CUDA/default feature checks and strict lint, but was stopped
during subsequent test-dependency compilation at the turn boundary.
Full assembled gate remains outstanding (target/p3b-assembled-retry.log);
do not claim full workspace acceptance.
Fresh 0.8B paired optimized campaign completed (X2 c0440c15, native
executable f79dce28, 8 fresh owned provider lifecycles, 64 timed requests,
47+3, context1024, configured 24GiB, ABBA per C1/C8, manifest files
authenticated). Exact response-bound output IDs/text, usage and finish,
all successful and clean shutdown. C1 native/vLLM 24.1796/65.21545
tok/s (37.076%); C8 42.62495/226.56605 (18.813%). No independent
numerical/state equivalence or SLO goodput claim. Idle VRAM restored
274452480 bytes, GPU busy0. Logs X2 target/p3b-paired-retry.log and
p3b-paired-08/comparison.json; 2B/27B paired campaigns remain open.
Remaining: measured native rowwise/attention closed regions, reducing
host dispatch and repeated private temporal work, paged/hybrid KV,
prefix/COW sharing and ragged refill/regroup. Reuse existing source,
state, resource, and compiled-region primitives. No separate engine.

### Prior checkpoint — P3A public native preparation and baseline recovery (27 Nov)

Fresh review at signed Phase 2 exit 02b4fbb2 confirmed L5 clean,
previous full gate 2,603/0/112. X2 was 62 commits behind at 450cea55;
verified incremental bundle SHA256 and fast-forward to exact 02b4fbb2,
single clean main. No push, new model acquisition, privilege changes,
pin changes or unrelated work. X2 gfx1151 Ryzen AI MAX+395, 96GiB
VRAM pool; all three approved original Qwen source manifests present.
Use actual source verification/admission for payload qualification.

Correct the critical ordinary original-source serving gap, not a second
runtime. Shared cold Qwen profile candidate widths 8/4/0 reused by
CUDA smart selection; ordinary HIP resolves requested/automatic
cohort with the original explicit SDK profile, actual active capacity,
backend admission and scheduler. Explicit SDK constructors keep their
semantics. CLI --cohort-width auto|0|4|8 and typed serve.cohort_width
(auto or omitted) flow through the existing CLI/config/TUI/Web preparation.
CUDA explicit width uses existing smart overrides, otherwise existing
auto unchanged. CPU and unqualified routes refuse GPU overrides.
Optional original ROCm --device-mib auto|MiB / serve.device_mib:
explicit envelope within live post-headroom availability, no clamping;
existing HipSourceBudget owns context partition and actual admission.
Legacy explicit local grammar unchanged. All policy resolves cold.
Comparator requires complete input/total usage before exact matched
usage/attested ratio; independent source/state/numerical proof still
separate. Updated user docs. Focused policy, budget, configuration,
comparison and owned-lifecycle checks passed; final typed CLI/config
checks and full isolated assembled gate pass at signed 50f6e276
(2,603 passed/0 failed/112 ignored, 326 Rust suites, 519s), including
portable release, TUI/Web, installer and benchmark/comparator checks.
The initial fixtures exposed CPU-device override and v2's deliberate
null refusal; final checks use the existing explicit-device contract
and literal auto, not a schema relaxation.

X2 locked vLLM0.33.0+rocm72 provider restored and validated (28 Nov).
Previously the pinned Python/venv, flake input and default CA path
were missing. User authorized online acquisition. Existing trusted
Nix CA bundle enabled fetching the unchanged locked inputs; the initial
online build stopped with 359/369 derivations available. Eight large
remaining ROCm7.2.3 binary-cache archives (2,423,034,224 bytes) were
recovered via bounded resumable HTTPS ranges and all compressed SHA256
hashes matched original signed cache metadata (85s). Bulk copy failed
on dependency order; exact-path dependency-ordered Nix copy with normal
signature validation registered all eight. Final locked offline build
passed (70s). X2 target/p3a-vllm-rocm is an actual Nix GC root for
/nix/store/fj4ixqrcw77mqi2wqqjkw1f1gxd6dkba-zerogravity-vllm-rocm.
Use ZG_VLLM_CACHE_HOME=$PWD/target/p3a-vllm-validation-cache for the
successfully prepared private Python/JIT environment. Old user cache
untouched. No model downloads, repinning or TLS/signature bypass.
Logs target/p3a-vllm-{cache-resume,cache-import-ordered,nix-finish,runtime-check,serving-validation}.log
and target/p3a-vllm-serving-validation/{08,2b,27b}/.
Actual distribution vLLM0.33.0+rocm72/Torch2.13.0+git733fca1/
Triton3.8.0+git669b31ac; HIP7.2.53211, gfx1151, BF16 GEMM passed.
All three original payload manifests independently verified; normal
optimized text-only serving with torch.compile and graph capture,
prefix caching disabled, BF16, context1024, max-num-seqs8, raw47+3
Completions, configured envelopes24/24/75GiB. Each C1/C8 cell one
warmup/two timed waves, 81/81 requests exact expected IDs and 47/3/50
usage per request, 243 output tokens. Fresh standalone median tok/s:
0.8B 53.58705/214.7124, 2B 36.32835/141.5806, 27B 3.79715/13.48045.
Each owned provider SIGTERM exit0, socket retired, actual device
returned to 270815232 bytes VRAM, 0% busy, no KFD owner. Private
isolated loopback. All validation passed in 463s. These are new
provider qualification cells, not paired comparison/parity evidence.
Native CLR7.2.4/glibc2.44 loader and previous toolchain paths exist.
Offline Phase2 build first lacked hyper-util sparse index; L5 actual
locked Linux CLI/SDK graph and local cache provided 22 required
crate archives (each SHA256 checked against Cargo.lock) plus 37
missing index entries, copied via verified2.23MB archive to a
private X2 execution Cargo home target/p3a-cargo-home. Original
shared cache unchanged; no dependency acquisition. Phase2 build retry
passed. Verified incremental bundle then fast-forwarded X2 to exact
50f6e276 and the incremental offline release build passed. Both hosts
clean at execution checkpoint; documentation-only acceptance follows.

Actual public native ROCm on X2, original BF16, HipRocBlasBf16MixedV2,
1024 context, 47-token raw Completions prompt + 3 output, private
loopback, one warmup per load, active limit8, real token metrics.
24GiB envelope on 0.8B/2B, 75GiB on 27B. Automatic width8:
0.8B C1 23.2614/C8 41.2765 tok/s, 2B C1 10.5900/C8 29.4667,
27B C1 2.2217. Explicit width0 0.8B C8 23.8878 tok/s.
Each cell has exact 47/3/50 usage per request and expected IDs
[248068,198,90700] (0.8B/2B), [248068,198,760] (27B). Both auto
C8 cells reached native peak8 and published three actual width8
cohorts; explicit sequential C8 published zero cohorts. All request
owners retired, SIGTERM joined listener/workers, socket refused after
exit. Final device VRAM returned to starting 270815232 bytes,
GPU idle and no KFD process owners. Rates are short offered-window
canaries, not a fresh vLLM comparison or sustained/long-context claim.
Logs: X2 target/p3a-phase2-build*, p3a-policy-build.log,
p3a-public-08-auto.log, p3a-public-rest.log and their per-load JSON;
L5 target/p3a-focused*, p3a-final-focused-2.log, p3a-assembled.log.
No additional product benchmark or scratch driver committed.

Review follow-through: native public readiness accepted for these
cells; exact pinned optimized vLLM restored and qualified. Establish
fresh paired original-source 0.8B/2B/27B baseline with the existing
owned lifecycle/comparator and matching effective settings. Remaining HIP device-greedy
feedback, native larger regions, ragged/paged/prefix state and
continuous refill are substantive measured Phase3 work, not
implemented by configuration changes. Reuse existing CUDA feedback,
state/cache and physical owners; do not prematurely promote a
new numerical or state path. No physical parity claim.

### Prior checkpoint — ordinary serving benchmark / bounded Phase 2 exit (27 Nov)

Started at clean signed 3ce1d39b (OA-10). Extended existing
tools/serve-bench.py, not a new benchmark runtime. One bounded SSE
reader (event/line 1 MiB, stream 16 MiB, existing 2048-event limit),
explicit Responses stateless single assistant text request, sequence,
model/response/item identity and terminal text/usage validation.
Length-limited terminal counted as successful transport completion,
separately reported. Failure/cancel/unsupported or truncated streams
never yield successful output digests. All routes normalize actual
input/output/total/cached usage; missing legacy input fields stay null.
Existing client clocks, offered-work accounting, token trace and
optional legacy token-ID metrics remain distinct; Responses refuses
legacy token-ID extension. Comparator applies same request kind to
both providers/warmups and compares normalized input/output/total
and finish. Report notes input/total completeness; cached counts are
not required equal. Matrix carries route metadata; default chat
unchanged. Source-free benchmark/comparator/owned-lifecycle/matrix
self-tests pass.

Actual ordinary CLI release CPU Qwen3.5-0.8B cached GGUF on L5,
canonical serve --offline, --backend cpu --device cpu:0, two workers,
active_per_worker1, context128/output8, pending8/host8192MiB,
one prepared owner aliases primary/alias. Private loopback and bearer.
Existing public tool CLI drives four varied prompts, open-loop burst
at t0, same max_tokens8. Raw Completions uses explicitly supplied
previously accepted one-user Qwen template for a matched fixture;
the generic benchmark never renders templates. Chat C1/C2,
Responses C2, preframed Completions C2 all 4/4, exact per-request
output SHA256, input/output/total usage and finish parity. Each cell
58 input/32 output/90 total, all length-limited, 16 successful
requests, 128 output tokens. Offered-window output tok/s:
2.4976/3.2687/3.2487/3.2453; wall12.81240/9.78989/9.85002/9.86047s,
respectively. Native peak1 then2, registration completed_requests
4/8/12/16, scheduler actual output counter deltas32 each; all
request readers, active/pending/in-progress retired, owned SIGTERM
joined HTTP/worker and socket refused after exit. No performance
comparison or token ITL from SSE; only functional CPU qualification.
First real harness mistakenly asserted scheduler attempted/completed
steps as request counts (36 steps for 4 requests); corrected to
registration performance completed_requests, retained failure log
and repeated without changing production inference.

Evidence: target/ordinary-bench-focused.log, target/ordinary-bench-live.py
(run-local driver, not a second product benchmark), target/ordinary-bench-live-1.log
(initial harness assertion), target/ordinary-bench-live-2.log and
target/ordinary-bench-live-2/{invocation,initial-health,workload,raw,
chat-c1,chat-c2,responses-c2,completions-c2,*-settled}.json.
Final source-free and native recheck passed (61.022s), again all
16/16 exact per-item output/usage/finish with native peak2 and joined
retirement. Logs target/ordinary-bench-final-live.log and
target/ordinary-bench-live-final/ (same reports). Full assembled
2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
User-facing instructions in docs/OPENAI.md. Root README unchanged.

Bounded Phase 2 scope: shared CLI/TUI/Web/control/serving and actual
public benchmark path. Previous accepted lifecycle, multiple admitted
models/aliases, qualified pipeline routes and trusted prefix-sharing
scope remain authoritative. No hosted multi-tenant, arbitrary pipeline
execution, new trained-model/media or provider claim. Those expansion
holds remain in owning plans. Next Phase 3 ROCm on X2 (gfx1151), fresh
matched vLLM original-source 0.8B/2B/27B baseline and native gap;
L5 only source authoring, exact commit bundle to X2 for execution.
Reuse current correctness/resource/ownership contracts and the
optimized vLLM recipe; do not revive superseded baselines.

### Prior checkpoint — OA-10 supported-capability compatibility closeout (27 Nov)

Started at clean signed 4735621b (OA-9A); previous assembled gate
2,597/0/112 and actual learned/SDK receipts retained. Remaining native
speech is finite, not streaming voice. No eligible TTS/image generation
or trained MiniLM source found in previous approved inventory; no new
acquisition. Close out actual supported protocols, not pretend full
cloud feature coverage.

Cold Endpoint::require_implemented now describes implemented protocol
families, including Responses/Conversations, Embeddings, finite speech
and text Realtime; synthesis/images refuse. Actual model capability
and admission remain in original registration. Updated serve help and
one canonical user-facing [endpoint matrix](../../../../docs/OPENAI.md);
root README untouched. Public unsupported_media_type now correctly
describes both JSON and multipart, same code/status. Realtime errors
feed original safe operational observer; no diagnostic details in the
standard Realtime event schema even with HTTP details enabled. Default
HTTP errors/objects and caller vs server correlation remain explicit.
Real socket refusal tests cover unavailable speech/image/cloud routes,
wrong audio Content-Type, authentication, unique server IDs and no
inference admission. Existing lifecycle test verifies safe Realtime
error observations. Focused63/0/0 strict lint.

Actual SDK object audit and changed consumers: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
Final assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
First SDK audit stopped on the documented boolean Response.store field,
which SDK2.33.0 accepts as an extra despite its omission in the generated
Response class. Official Responses wire examples include it. Retained
existing storage semantics; narrowly corrected the audit (no source
relaxation). Retry passed full actual model SDK object checks, replay,
cancellation, CLI/native/attached-Web lifecycle and Realtime parity.
Logs target/oa10-focused.log, target/oa10-sdk.log (initial audit failure),
target/oa10-sdk-retry.log, target/oa10-assembled.log.
Prior OA-6C/7D/7E actual installed SDK media evidence retained: no
change to learned execution or wire success projection. Trained MiniLM
and native-only Gemma public promotion stay unqualified; no voice/TTS,
image generation, WebRTC, general media, tools or structured-output grant.

Next: ordinary public serving and benchmark acceptance with actual
supported text CLI/SDK, stable matched workload and explicit metrics;
then ROCm/vLLM, CUDA/vLLM, Vulkan and optional compiled providers in
the ordered plan. Do not wait on unauthorized acquisition.

### Prior checkpoint — OA-9A native text Realtime (27 Nov)

Recovered signed OA-7E 1585b579, complete 2,596/0/112 assembled gate.
No approved trained TTS, image-generation or MiniLM source found in the
visible existing inventory; no acquisition. Advanced the ready text
Realtime capability rather than pretending support for missing media.

Authenticated /v1/realtime?model=alias uses the existing listener,
WebSocket transport, request IDs, original registration and semantic
Runtime/worker/receipt. Explicit opt-in only on ordinary CPU Qwen text
adapter; all other adapters default false. Recheck captured registration
and admission on every response, with no retained decoder/model pin or
second worker. Catalog, Web and TUI expose the same capability.
Strict text-only session settings, user message items, response creation,
text deltas and terminal events, exact native usage, response cancellation.
Retain only bounded message history; append assistant only on a valid
completed stop terminal. Length, failure and cancellation never commit
an assistant turn. Session charge 512 KiB; history 64 items/32 KiB,
per-text <=8 KiB subject to frame limit, 256 client events, existing
frame/wire limits and 180s response deadline. Original cancel on peer
close, explicit cancel or joined shutdown. No response resumption,
audio buffers, VAD, tools, WebRTC or latency claim.
Gemma AST malformed completed generated text is an inference-state
failure, not malformed source; incomplete remains incomplete.

Actual installed OpenAI SDK2.33.0 + websockets16.0, existing CPU Qwen
0.8B GGUF: two sequential SDK text turns equal direct native text,
usage and finish (input19/output8/total27, input27/output8/total35;
both incomplete at the deliberately small limit). Strict installed
RealtimeServerEvent validation, actual model unload and retirement,
test 22.59s. Controlled socket test covers completed history, incomplete,
failure, stale registration and cancellation/close/shutdown retirement.
Focused 62/0/0 and strict lint before final metadata/error projection;
final assembled evidence: 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
Logs target/oa9a-compile.log, target/oa9a-focused.log,
target/oa9a-sdk.log, target/oa9a-assembled.log.

Next: assess remaining genuinely qualified Realtime tasks on the same
Runtime and close OA-10 for implemented capabilities. Finite speech
receipts do not imply streaming ASR or voice eligibility; missing media
source and trained acceptance stay explicit, not simulated. Then ordinary
serving/benchmark acceptance and ordered ROCm/CUDA/Vulkan parity.

### Prior checkpoint — OA-7E source-supported speech translation (27 Nov)

Started clean signed 05c54e5d on sole L5 main. Reused original cached
Gemma4 E2B audio/language source, native model, tokenizer, existing
worker/registry/receipt and strict multipart/WAV route. No model or SDK
download. OA-6 actual trained MiniLM acquisition remains open.

One explicit SpeechTask (Transcription/Translation) on existing SpeechJob,
same typed receipt and physical owner; existing native transcription
request shape is unchanged, request_translation uses the shared input
shape. Terminal identifies its task; usage counts actual generation
including the bilingual source line, English delimiter and stop token.
SpeechRecognizer opt-in native supports_translation and independent
public_translation (default false), with captured registration policy.
Public TranscriptionLimits now includes task as well as exact original
registration ID and bounds; no ASR grant can authorize AST or vice versa.
Catalog native translation fact, public visibility only on actual public
ASR or AST grant. Separate translation counters, no fake text-generator
tokens/second scheduler. Existing adapters default to explicit refusal.

Gemma source-family SpeechTask, exact same authenticated non-thinking
single audio turn and actual placeholder rows, model-card AST structure:
"Transcribe the following speech segment, then translate it into English.
Output the transcription, then a newline and 'English: ' followed by the
translation." (one space between sentences in actual rendered prompt).
This is compact automatic source-language prompt, fixed target English;
no arbitrary prompt/language control or claim of language detection.
Same greedy finite decoder and stop IDs. Model emits source + exactly
one newline + English-labelled target. Family projects target using a
range into original charged decoded text, requires nonempty source and
target single lines; malformed completed output refuses, incomplete
length remains explicitly incomplete. Does not infer correctness from
a label. Native request_translation and translation_prompt_tokens
exposed on original candidate; public candidate defaults remain false.

POST /v1/audio/translations: same authenticated fixed/chunked multipart
collector, strict PCM16 mono16k WAV and physical F32 copy, limits,
original receipt/cancellation and hard600s speech deadline. Only
supported json(default)/text, deterministic zero/omitted temperature,
neutral stream=false or omitted (no streaming); unsupported controls
refuse. Translation JSON is exact SDK Translation schema {text}, not
ASR usage schema; native receipt/counters retain all actual usage.
Length422 translation_incomplete, bounded projection and retained bytes.
Task mismatched terminal cannot be successful. No translation-only
HTTP mathematics, separate listener or inference owner.

Independent original HF/PyTorch speech.py --translate, using existing
locally synthesized Spanish "Hola mundo." (eSpeak NG es, speed200,
same ffmpeg PCM16 mono16k and amplitude trim as OA-7C). 9558 samples,
0.597375s, 15 real audio rows,56 prompt IDs; actual generated IDs
[21529,13812,107,27832,236787,26352,1902,106], stop, exact raw output
"Hola mundo\nEnglish: Hello world". This qualifies only a synthesized
single-utterance case, not broad multilingual accuracy or performance.
Actual learned installed OpenAI SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
Focused314/0/6 (33 suites) and strict Clippy passed. Existing socket
fixture expanded for native-only, ASR-only, AST-public-only and dual
public registrations, crossed task preflight refusal, native translation
receipt, fixed/chunked JSON/text, incomplete result refusal, separate
usage and cancellation. Family malformed bilingual output test passed.
Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
Logs target/oa7e-reference.log, target/oa7e-compile.log,
target/oa7e-focused.log, target/oa7e-sdk.log, target/oa7e-assembled.log.
Prior actual SDK fixture generalized, retains original ASR test.
Translation test uses existing cache and SDK env plus
ZG_GEMMA4_TRANSLATION_REFERENCE and ZG_GEMMA4_TRANSLATION_WAV, release
locked/offline -p zerogravity --no-default-features --features
model-gemma4-audio-candidate,serve --test transcription_candidate
wire::actual_spoken_translation_through_openai_sdk
-- --ignored --exact --nocapture --test-threads=1.

Next: investigate existing approved source/cache inventory for a real
learned speech synthesizer. Read-only L5 inventory found installed
python3.13-kokoro-0-unstable-2025-06-16 but no learned tensor/voice files
in package or visible model cache roots. The reference package defaults
to hexgrad/Kokoro-82M and downloads weights when absent; do not invoke
that acquisition. No authorized new model downloads; do not
use eSpeak/ffmpeg as production TTS or treat the audio encoder as a
synthesizer. If no eligible cached source, retain explicit synthesis
blocker and advance next ready capability in OA-8/OA-9. Image
generation/edit/variation requires actual image generator weights, not
a vision encoder or procedural dummy image. Realtime must reuse actual
native session/task semantics. Natural speech, production latency and
built-in ASR/AST public promotion remain unqualified. No new source
download or fabricated capability.


## Appendix B — complete post-OA-7D commit and engineering-document delta

The predecessor pack Appendix C contains the reachable ledger from the beginning through OA-7D. The following continuation is derived from Git; the large newly added predecessor handoff is linked rather than duplicated, with its exact bytes retained in Git and the original file. All other captured engineering prose deltas are exact. No separate evidence gate is introduced.

### 1585b579 feat(audio): qualify native speech-to-English translation

```text
1585b5790634cd1276d7796c7aef0bba8f2c900a
2026-11-27T10:23:41Z
feat(audio): qualify native speech-to-English translation

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/TODO.md
M	.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
M	.agents/plans/serving-and-speculation/TODO.md
M	crates/zerogravity-cli/src/tui/performance.rs
M	crates/zerogravity-cli/src/web/wire.rs
M	crates/zerogravity-engine/src/diagnostics.rs
M	crates/zerogravity-engine/src/router/dispatch.rs
M	crates/zerogravity-engine/src/router/registry.rs
M	crates/zerogravity-engine/src/router/statistics.rs
M	crates/zerogravity-engine/src/runtime.rs
M	crates/zerogravity-engine/src/transcription.rs
M	crates/zerogravity-model-gemma4/src/audio/mod.rs
M	crates/zerogravity-model-gemma4/src/audio/transcription.rs
M	crates/zerogravity-model-gemma4/src/text/tokenizer.rs
M	crates/zerogravity-serving/src/http/transcription.rs
M	crates/zerogravity-serving/src/http/transcription/tests.rs
M	crates/zerogravity-serving/src/http/transport.rs
M	crates/zerogravity-serving/src/service.rs
M	crates/zerogravity/src/runtime.rs
M	crates/zerogravity/src/serving/facade.rs
M	crates/zerogravity/src/transcription.rs
M	crates/zerogravity/tests/fixtures/transcription_sdk.py
M	crates/zerogravity/tests/transcription_candidate.rs
M	tools/gemma4-audio-reference/speech.py
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 3865cab3..52bc12ca 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,18 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 27 Nov — OA-7E native speech translation
+
+One original speech job with task-bound public limits/receipt, separate
+native/public AST capability and usage counters. Source-owned automatic
+source language -> English AST prompt, strict target-line projection
+and shared multipart WAV translation JSON/text route. Independent
+original F32 reference Spanish "Hola mundo" -> "Hello world" (9558
+samples,15 audio rows,56 prompt IDs,8 generated including stop).
+Actual learned SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
+Focused314/0/6, strict lint. Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
+No built-in public grant, natural-speech quality, TTS or GPU claim.
+
 ## 27 Nov — OA-7D transcription protocol
 
 Explicit public speech registration gate and exact effective admission
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 7a765709..7a6138ea 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -29,7 +29,10 @@ speech reference and native learned SDK transcription/cancellation pass;
 complete assembled gate passed. OA-7D public transcription wire adapter
 implemented over original native receipt and explicit eligibility; focused
 checks, actual learned SDK and complete assembled workspace gate passed.
-Built-in Gemma candidate stays native-only.
+OA-7E adds native speech-to-English translation and the same multipart
+wire with distinct registration/task qualification. Independent learned
+Spanish speech reference, focused checks, actual learned SDK and
+complete assembled workspace gate passed. Built-in Gemma stays native-only.
 Appendix D preserves every post-M1 landing narrative, changed paths and
 exact engineering prose delta; Appendix B records unresolved markers.
 The preceding [UX-P-M1 pack](FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md),
@@ -57,7 +60,92 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — OA-7D capability-gated transcription wire (27 Nov)
+### Current checkpoint — OA-7E source-supported speech translation (27 Nov)
+
+Started clean signed 05c54e5d on sole L5 main. Reused original cached
+Gemma4 E2B audio/language source, native model, tokenizer, existing
+worker/registry/receipt and strict multipart/WAV route. No model or SDK
+download. OA-6 actual trained MiniLM acquisition remains open.
+
+One explicit SpeechTask (Transcription/Translation) on existing SpeechJob,
+same typed receipt and physical owner; existing native transcription
+request shape is unchanged, request_translation uses the shared input
+shape. Terminal identifies its task; usage counts actual generation
+including the bilingual source line, English delimiter and stop token.
+SpeechRecognizer opt-in native supports_translation and independent
+public_translation (default false), with captured registration policy.
+Public TranscriptionLimits now includes task as well as exact original
+registration ID and bounds; no ASR grant can authorize AST or vice versa.
+Catalog native translation fact, public visibility only on actual public
+ASR or AST grant. Separate translation counters, no fake text-generator
+tokens/second scheduler. Existing adapters default to explicit refusal.
+
+Gemma source-family SpeechTask, exact same authenticated non-thinking
+single audio turn and actual placeholder rows, model-card AST structure:
+"Transcribe the following speech segment, then translate it into English.
+Output the transcription, then a newline and 'English: ' followed by the
+translation." (one space between sentences in actual rendered prompt).
+This is compact automatic source-language prompt, fixed target English;
+no arbitrary prompt/language control or claim of language detection.
+Same greedy finite decoder and stop IDs. Model emits source + exactly
+one newline + English-labelled target. Family projects target using a
+range into original charged decoded text, requires nonempty source and
+target single lines; malformed completed output refuses, incomplete
+length remains explicitly incomplete. Does not infer correctness from
+a label. Native request_translation and translation_prompt_tokens
+exposed on original candidate; public candidate defaults remain false.
+
+POST /v1/audio/translations: same authenticated fixed/chunked multipart
+collector, strict PCM16 mono16k WAV and physical F32 copy, limits,
+original receipt/cancellation and hard600s speech deadline. Only
+supported json(default)/text, deterministic zero/omitted temperature,
+neutral stream=false or omitted (no streaming); unsupported controls
+refuse. Translation JSON is exact SDK Translation schema {text}, not
+ASR usage schema; native receipt/counters retain all actual usage.
+Length422 translation_incomplete, bounded projection and retained bytes.
+Task mismatched terminal cannot be successful. No translation-only
+HTTP mathematics, separate listener or inference owner.
+
+Independent original HF/PyTorch speech.py --translate, using existing
+locally synthesized Spanish "Hola mundo." (eSpeak NG es, speed200,
+same ffmpeg PCM16 mono16k and amplitude trim as OA-7C). 9558 samples,
+0.597375s, 15 real audio rows,56 prompt IDs; actual generated IDs
+[21529,13812,107,27832,236787,26352,1902,106], stop, exact raw output
+"Hola mundo\nEnglish: Hello world". This qualifies only a synthesized
+single-utterance case, not broad multilingual accuracy or performance.
+Actual learned installed OpenAI SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
+Focused314/0/6 (33 suites) and strict Clippy passed. Existing socket
+fixture expanded for native-only, ASR-only, AST-public-only and dual
+public registrations, crossed task preflight refusal, native translation
+receipt, fixed/chunked JSON/text, incomplete result refusal, separate
+usage and cancellation. Family malformed bilingual output test passed.
+Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
+Logs target/oa7e-reference.log, target/oa7e-compile.log,
+target/oa7e-focused.log, target/oa7e-sdk.log, target/oa7e-assembled.log.
+Prior actual SDK fixture generalized, retains original ASR test.
+Translation test uses existing cache and SDK env plus
+ZG_GEMMA4_TRANSLATION_REFERENCE and ZG_GEMMA4_TRANSLATION_WAV, release
+locked/offline -p zerogravity --no-default-features --features
+model-gemma4-audio-candidate,serve --test transcription_candidate
+wire::actual_spoken_translation_through_openai_sdk
+-- --ignored --exact --nocapture --test-threads=1.
+
+Next: investigate existing approved source/cache inventory for a real
+learned speech synthesizer. Read-only L5 inventory found installed
+python3.13-kokoro-0-unstable-2025-06-16 but no learned tensor/voice files
+in package or visible model cache roots. The reference package defaults
+to hexgrad/Kokoro-82M and downloads weights when absent; do not invoke
+that acquisition. No authorized new model downloads; do not
+use eSpeak/ffmpeg as production TTS or treat the audio encoder as a
+synthesizer. If no eligible cached source, retain explicit synthesis
+blocker and advance next ready capability in OA-8/OA-9. Image
+generation/edit/variation requires actual image generator weights, not
+a vision encoder or procedural dummy image. Realtime must reuse actual
+native session/task semantics. Natural speech, production latency and
+built-in ASR/AST public promotion remain unqualified. No new source
+download or fabricated capability.
+
+### Prior checkpoint — OA-7D capability-gated transcription wire (27 Nov)
 
 Started from clean signed 83c79f1e on sole L5 main. Prior native learned
 transcript and decoder/encoder evidence reused. No new model, source
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 3d84ba6b..23c1a298 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -841,8 +841,13 @@ Focused247/0/2 strict lint. Assembled: 2,593/0/112 (324 Rust suites, 617s), comp
 OA-7D capability-gated multipart PCM16 WAV, original public registration
 and receipt, JSON exact usage/text, strict controls/length and output
 limits. Focused249/0/3 strict lint. Actual learned: actual installed OpenAI SDK2.33.0 strict JSON "Hello world", input41/output3/total44, exact independent reference; 264.264s SDK completion, real learned wire test passed292.73s including retirement.
-Assembled: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed. OA-7E actual source-supported translation
-next; no natural-speech quality, TTS or streaming claim.
+Assembled: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed. OA-7E source-supported AST through same speech task/receipt and
+capability-gated multipart translations, original model-owned bilingual
+prompt and target projection, independent Spanish "Hola mundo" ->
+"Hello world" reference. Actual learned SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
+Focused314/0/6 strict lint. Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
+Next real synthesis source inventory or next ready modality. No
+natural-speech quality, TTS or streaming claim.
 Preserve the original runtime, admission and listener owner.
 
 - [ ] Close the [OpenAI-compatible serving iteration](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md):
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index 21e07ef3..fa700f87 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -23,7 +23,7 @@ Current unit: [OA-7 Audio](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATI
 OA-7A original cached Gemma 4 E2B waveform-to-language-token CPU reference
 and actual learned numerical parity passed; OA-7B shared original source
 and native audio-conditioned F32 decoder prefill/continuation parity passed.
-OA-7C native model prompt/Runtime transcription implemented and focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7D explicit capability-gated multipart transcription wire focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7E source-supported translation next. OA-6A/B/C workspace-qualified;
+OA-7C native model prompt/Runtime transcription implemented and focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7D explicit capability-gated multipart transcription wire focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7E native/source-supported translation and shared wire implemented, focused-qualified; actual learned SDK and assembled workspace gate passed. OA-6A/B/C workspace-qualified;
 MiniLM trained-source authorization/parity and built-in public eligibility
 remain open. No new model download.
 OA-4 fully accepted after the serial resident lifecycle retry; OA-5
diff --git a/.agents/plans/TODO.md b/.agents/plans/TODO.md
index a22479ba..fba2a5c5 100644
--- a/.agents/plans/TODO.md
+++ b/.agents/plans/TODO.md
@@ -233,7 +233,7 @@ selected model performance/trend and reported layer placement
 acceptance (CPU/native/Firefox/HTTP, SDK listener, simultaneous transfers,
 actual CUDA layer/counters), full native link/launch and strict lint pass.
 Final assembled private-network gate on ad7a4178 passed 2,539 passed, zero failures, 109 explicit skips across 318 Rust suites; release Web/TUI/installer/scripts passed. UX-P accepted. Proceed to
-public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed), then ordinary benchmarks and ordered performance phases.
+public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire focused-qualified, actual learned SDK and assembled workspace gate passed), then ordinary benchmarks and ordered performance phases.
 Optional deeper profiling is not a blocker; see live handoff.
 General UMA/foreign backing, device-write host read, unqualified model/
 backend/media and other expansion holds remain explicit. Historical
diff --git a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
index a362edab..cc54eafc 100644
--- a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
+++ b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
@@ -1712,10 +1712,26 @@ independent charged bounded projection, length422, output413, original
 disconnect cancellation and joined lifecycle. Focused249/0/3 strict
 lint, real socket control tests pass. Actual learned SDK:
 actual installed OpenAI SDK2.33.0 strict JSON "Hello world", input41/output3/total44, exact independent reference; 264.264s SDK completion, real learned wire test passed292.73s including retirement. Assembled: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed.
-Built-in candidate stays native-only. **OA-7E:** original model-card
-supported audio translation with real source and non-English speech
-qualification; TTS and streaming only actual capability. Natural
-speech/general quality before built-in production model promotion.
+Built-in candidate stays native-only.
+
+**OA-7E (27 Nov): source-supported speech translation.** Explicit AST
+task in same native SpeechJob/receipt/registry, independent native/public
+translation declaration, task-bound exact admission limits and separate
+usage counters. Model-owned instruction-first automatic source language
+to English, same audio rows, tokenizer, decoder and original stop IDs.
+Gemma AST bilingual terminal parsed only at actual family boundary:
+source line + newline + English-labelled target. Native result carries
+task and actual input/output usage, including generated source and stop.
+Same authenticated fixed/chunked multipart PCM16 mono16k WAV route
+/v1/audio/translations, exact SDK JSON {text} or text output, strict
+unsupported controls, length422 and original cancellation/deadline.
+Independent actual original F32 Spanish synthesized "Hola mundo" ->
+"Hello world", 9558 samples,15 audio rows,56 prompt IDs,8 output IDs.
+Actual learned SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
+Focused314/0/6 strict lint. Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
+Natural speech/general quality before built-in production model
+promotion. TTS and streaming only actual qualified capability; if no
+approved source cached, keep explicit blocker and advance ready work.
 
 ### OA-8 — Images
 
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index c3f1a2b0..ef5d4fa4 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -250,9 +250,15 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   native-only; explicit test-only learned adapter for wire qualification.
 - [x] OA-7D actual learned installed SDK: actual installed OpenAI SDK2.33.0 strict JSON "Hello world", input41/output3/total44, exact independent reference; 264.264s SDK completion, real learned wire test passed292.73s including retirement.
 - [x] OA-7D assembled workspace gate: 2,595/0/112 (324 Rust suites, 904s), complete isolated gate passed.
-- [ ] OA-7E: source-supported audio translation using original Gemma4 AST
-  semantics and actual non-English speech reference; shared Runtime
-  receipt, truthful public translation only on qualification.
+- [x] OA-7E implementation: explicit AST task in original SpeechJob/
+  registry/receipt, distinct native/public capability and usage counters,
+  task-bound admission, actual model-owned bilingual prompt and strict
+  English target projection. Shared multipart PCM16 mono16k WAV
+  /v1/audio/translations, JSON {text}/text, length422 and cancellation.
+  Independent original F32 synthesized Spanish "Hola mundo" ->
+  "Hello world",56 prompt/8 output IDs. Focused314/0/6 strict lint.
+- [x] OA-7E actual learned installed SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
+- [x] OA-7E assembled workspace gate: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
 - [ ] Remaining OA-7: natural speech/general quality qualification before
   built-in production model promotion; synthesis/streaming only actual
   supported capability, no new model acquisition without authorization.
```

### 4735621b feat(serving): add bounded native text realtime sessions

```text
4735621b9a567f932e087961af6f6be79d9f185e
2026-11-27T13:19:33Z
feat(serving): add bounded native text realtime sessions

Qualify exact original CPU Qwen semantic turns through the installed OpenAI SDK and original receipt, admission and cancellation. Correct malformed generated AST terminal classification. Full isolated gate: 2597 passed, 0 failed, 112 explicit skips. Preserve requested historical OA-7D handoff and reconcile owning plans.

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
A	.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md
A	.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/TODO.md
M	.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
M	.agents/plans/serving-and-speculation/TODO.md
M	crates/zerogravity-cli/src/tui/performance.rs
M	crates/zerogravity-cli/src/web/wire.rs
M	crates/zerogravity-engine/src/diagnostics.rs
M	crates/zerogravity-engine/src/model_instance.rs
M	crates/zerogravity-engine/src/router/dispatch.rs
M	crates/zerogravity-engine/src/router/registry.rs
M	crates/zerogravity-engine/src/runtime.rs
M	crates/zerogravity-model-gemma4/src/audio/transcription.rs
M	crates/zerogravity-serving/src/http.rs
A	crates/zerogravity-serving/src/http/realtime.rs
M	crates/zerogravity-serving/src/http/transport.rs
M	crates/zerogravity-serving/src/http/websocket.rs
M	crates/zerogravity-serving/src/realtime.rs
M	crates/zerogravity-serving/src/server.rs
M	crates/zerogravity-serving/src/server/websocket_tests.rs
A	crates/zerogravity-serving/src/server/websocket_tests/realtime.rs
M	crates/zerogravity-serving/src/service.rs
M	crates/zerogravity-serving/tests/cold_server.rs
M	crates/zerogravity/src/builtins/text/cpu.rs
M	crates/zerogravity/src/serving/facade.rs
A	crates/zerogravity/tests/fixtures/realtime_sdk.py
A	crates/zerogravity/tests/realtime_candidate.rs
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 52bc12ca..a91ca24d 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,20 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 27 Nov — OA-9A native text Realtime
+
+Original semantic Runtime/registration/receipt over existing WebSocket
+listener, bounded text-only conversation state, native usage and
+cancellation. Explicit CPU Qwen capability, no additional decoder or
+scheduler. Actual installed SDK2.33.0/websockets16.0 on cached Qwen0.8B
+GGUF, two turns exact native text and usage (19/8/27 and 27/8/35, both
+length/incomplete); strict actual event schema, test22.59s with retirement.
+Controlled real sockets qualify complete history, failure, stale
+registration, cancellation and joined shutdown. AST invalid generated
+terminal now inference-state failure. Focused62/0/0 strict lint;
+final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+No media/voice, latency or physical GPU performance claim.
+
 ## 27 Nov — OA-7E native speech translation
 
 One original speech job with task-bound public limits/receipt, separate
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 7a6138ea..d13a3fd8 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -2,12 +2,11 @@
 
 Canonical cross-window entry point for `/home/pvl/spaces/abird/src/zerogravity`.
 
-**Latest complete takeover (27 Nov, through OA-4B):**
-[FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md).
-Read §§0–13 first for current architecture, acceptance, limitations and next
-work. The [standalone OA-4C continuation prompt](NEXT_AGENT_2026-11-27_OA4C.md)
-is the historical entry to the current work; use the live checkpoint below.
-OA-4B already committed at 89822f40; no production rework required.
+**Latest complete takeover (27 Nov, through OA-7D):**
+[FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md).
+Read §§0–13 and Appendix F. The [OA-7E continuation prompt](NEXT_AGENT_2026-11-27_OA7E.md)
+is historical: the interrupted work landed at signed 1585b579.
+Use the live checkpoint below for subsequent work.
 OA-4A–E and OA-5 current-capability Chat/legacy Completions accepted.
 OA-6A source-bound native BERT candidate passed full workspace revalidation.
 OA-6B native embedding tasks, shared worker/registry lifecycle and the
@@ -60,7 +59,50 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — OA-7E source-supported speech translation (27 Nov)
+### Current checkpoint — OA-9A native text Realtime (27 Nov)
+
+Recovered signed OA-7E 1585b579, complete 2,596/0/112 assembled gate.
+No approved trained TTS, image-generation or MiniLM source found in the
+visible existing inventory; no acquisition. Advanced the ready text
+Realtime capability rather than pretending support for missing media.
+
+Authenticated /v1/realtime?model=alias uses the existing listener,
+WebSocket transport, request IDs, original registration and semantic
+Runtime/worker/receipt. Explicit opt-in only on ordinary CPU Qwen text
+adapter; all other adapters default false. Recheck captured registration
+and admission on every response, with no retained decoder/model pin or
+second worker. Catalog, Web and TUI expose the same capability.
+Strict text-only session settings, user message items, response creation,
+text deltas and terminal events, exact native usage, response cancellation.
+Retain only bounded message history; append assistant only on a valid
+completed stop terminal. Length, failure and cancellation never commit
+an assistant turn. Session charge 512 KiB; history 64 items/32 KiB,
+per-text <=8 KiB subject to frame limit, 256 client events, existing
+frame/wire limits and 180s response deadline. Original cancel on peer
+close, explicit cancel or joined shutdown. No response resumption,
+audio buffers, VAD, tools, WebRTC or latency claim.
+Gemma AST malformed completed generated text is an inference-state
+failure, not malformed source; incomplete remains incomplete.
+
+Actual installed OpenAI SDK2.33.0 + websockets16.0, existing CPU Qwen
+0.8B GGUF: two sequential SDK text turns equal direct native text,
+usage and finish (input19/output8/total27, input27/output8/total35;
+both incomplete at the deliberately small limit). Strict installed
+RealtimeServerEvent validation, actual model unload and retirement,
+test 22.59s. Controlled socket test covers completed history, incomplete,
+failure, stale registration and cancellation/close/shutdown retirement.
+Focused 62/0/0 and strict lint before final metadata/error projection;
+final assembled evidence: 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+Logs target/oa9a-compile.log, target/oa9a-focused.log,
+target/oa9a-sdk.log, target/oa9a-assembled.log.
+
+Next: assess remaining genuinely qualified Realtime tasks on the same
+Runtime and close OA-10 for implemented capabilities. Finite speech
+receipts do not imply streaming ASR or voice eligibility; missing media
+source and trained acceptance stay explicit, not simulated. Then ordinary
+serving/benchmark acceptance and ordered ROCm/CUDA/Vulkan parity.
+
+### Prior checkpoint — OA-7E source-supported speech translation (27 Nov)
 
 Started clean signed 05c54e5d on sole L5 main. Reused original cached
 Gemma4 E2B audio/language source, native model, tokenizer, existing
# Full predecessor handoff addition retained verbatim in its original file:
# .agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md
# Read that linked pack (including A–F); exact added bytes remain in Git.
# This one large historical file addition is referenced rather than duplicated.

diff --git a/.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md b/.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md
new file mode 100644
index 00000000..1ff54529
--- /dev/null
+++ b/.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md
@@ -0,0 +1,60 @@
+You are taking over ZeroGravity. Continue implementation in:
+
+/home/pvl/spaces/abird/src/zerogravity
+
+### 1. Acquire complete project context
+
+Read in this order:
+
+1. AGENTS.md
+2. .agents/plans/README.md
+3. .agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md — §§0–13 first, then Appendix F (OA-7E recovery).
+4. .agents/plans/FULL_IMPLEMENTATION_PLAN.md
+5. .agents/docs/CURRENT_HANDOFF.md and .agents/docs/CURRENT_BASELINE.md
+6. .agents/plans/TODO.md
+7. .agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md — especially §§6–10, 17–25, 30–37 and OA-6/OA-7.
+8. .agents/plans/serving-and-speculation/TODO.md
+9. .agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md; .agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md; relevant state, physical resource, scheduler, model/source/numerical and multimodal contracts.
+10. Read the relevant prior comprehensive pack and owning plans before revisiting any rejected approach or frozen evidence.
+
+The new pack preserves every post-OA-4B landing (11 signed implementation checkpoints), original narratives and exact engineering-document changes in Appendix D. Appendix E preserves the previous complete main body and links every older comprehensive pack through the original October design. Appendix A indexes the engineering corpus; B snapshots unresolved markers; C is the full reachable Git ledger; F preserves interrupted OA-7E investigation and a time-stamped diagnostic WIP snapshot. Earlier next-agent prompts are historical, not instructions. Live source, actual executed evidence, AGENTS.md and owner TODOs remain authoritative.
+
+### 2. Revalidate actual repository and execution authority
+
+Last independently confirmed accepted implementation:
+05c54e5d73f193543c725dfba64d1a039f2075e6 — OA-7D.
+OA-7C: 83c79f1eda16b28401c0bf6728637bdfd2a625ab.
+OA-7B: 642b72f38db8dcb77a758d10526ba9aa5a3a4fa8.
+OA-7A: cec65c4f5cda4aaa807c21e8c69ab3c9b8491914.
+OA-6C: fa269df16d24cfaab9ff2c4f4863f4160f10d87f.
+OA-5: 70e9809c209794b4b98689dbf6f78e57dc6555f0.
+Accepted UX-1–10: 1b8de1cb87fa4815655cbb6700e6633946f93305.
+Accepted bounded Phase 1 exit: d5030ad4ce476b913a46056d492992ccf1b8edf7.
+
+Do NOT assume a clean checkout or that HEAD is still 05c54e5d. During handoff, OA-7E changes appeared progressively in the reference script, native model, engine, SDK, serving and test files; the worktree may have an active writer or a durable test job. The independent reference succeeded and a development compile passed; check the live status of any subsequent tests/commits. Coordinate/establish the owner and review staged, unstaged and untracked changes before touching source. Do not replay the captured patch on top of existing or newer work. If OA-7E has since landed, verify it and continue the next open coherent unit instead.
+
+Use **dotlink---l5 as the sole source-authoring connector**. L5 main is the only persistent checkout/branch. Revalidate HEAD, local tracking ref (not remote live state), worktrees, durable jobs, resource owners, available RAM and disk. X2/A1 execution/testing only; sync exact authorized L5 commits via verified incremental Git bundles when needed. Preserve all unrelated and in-flight work. No destructive Git, unapproved model/SDK downloads, privilege changes, GPU resets, unrelated cache/process cleanup or push. Sign commits; never disable signing. Root README is user-authored and stays unchanged.
+
+### 3. Accepted scope and important open boundaries
+
+Phase 1 bounded foundations; UX-1–10 and UX-P4B, live model metrics and model-local backend/device selector; OA-1 through OA-5 supported text contracts are accepted. OA-6A/B/C embedding implementation, shared runtime and wire/SDK fixture are qualified, NOT trained MiniLM parity or built-in public eligibility. MiniLM original Safetensors (~90.9 MB plus config/tokenizer/module closure) acquisition remains subject to explicit authorization. Do not interpret bare "next" as download permission.
+
+OA-7A/B real cached Gemma4 E2B F32 audio encoder, one shared verified-window source, audio-conditioned prefill/decode qualified. Correct PLE semantics: PAD token lookup, learned PLE projection from merged audio embedding. OA-7C native transcription through shared Runtime and OA-7D strict authenticated multipart PCM16 mono16k WAV JSON/text endpoint accepted. Actual installed OpenAI SDK 2.33.0 on synthesized "Hello world": input 41, output 3 including stop, total 44; 264.264s CPU reference, 292.73s real lifecycle test. Full isolated gate 2,595/0/112 across 324 suites (904s), strict lint and release/installer checks passed. Explicit test-only public adapter, built-in Gemma candidate remains native-only. No general natural-speech, throughput, GPU audio, speech synthesis, translation or streaming acceptance follows.
+
+### 4. Next coherent implementation unit — recover/finish OA-7E
+
+Read Appendix F and live diff/source. A local synthesized Spanish speech reference already ran on original cached Gemma4/PyTorch/Transformers: 9,558 samples, 15 audio rows, reference output "Hola mundo\nEnglish: Hello world", original stop token. The WIP adds distinct speech task and native/public translation eligibility, source model prompt and target-line extraction, original shared receipt/scheduler and multipart /v1/audio/translations. Inspect actual implementation and results; do not assume acceptance from compilation or the reference. Retain distinct task/registration/limit identity, real output token accounting (including generated source transcript and stop), cancellation/length/failure semantics, no unlabeled/source-only fallback masquerading as English. Verify exact reference prompt and actual native English result, explicit public test adapter and official SDK, malformed/unsupported controls, atomic complete outputs, disconnect/cancellation, shared physical admission and joined retirement. Reuse OA-7D unchanged evidence; regression test affected transcription and mixed-task consumers. Run the mandatory private-network assembled gate on the coherent final batch. Keep natural speech/general quality and production eligibility gated.
+
+If source/SDK acquisition or natural-speech quality remains blocked, document it and advance independent ready work, never simulate a model capability. TTS requires real learned synthesis source; OA-8 real generation/edit/variation (not just a vision encoder); OA-9 bounded Realtime over actual common capabilities; OA-10 endpoint/SDK/lifecycle/help closeout.
+
+### 5. Remaining implementation order
+
+Finish remaining applicable public-serving capabilities (including OA-6 trained acceptance when authorized), ordinary benchmark/serving acceptance; then match or beat optimized matched vLLM on ROCm, CUDA, native Vulkan; only then concrete optional MIGraphX/TensorRT/IREE/ONNX Runtime providers. Original Hugging Face/Safetensors and GGUF primary; no mandatory ONNX conversion or external graph compiler in native execution. Respect current holds (including Renoir/gfx90c) and earlier rejected selectors; no performance claim from compilation, synthetic fixtures or reference CPU times.
+
+### 6. Engineering contract and cadence
+
+Preserve one Runtime, ControlPlane, shared Actions slot, process-local Selection, typed ConfigDocument, source/cache/transfer owners, semantic admission, registry, scheduler, workers, listener, original request receipt, StateRoot/SessionAuthority and physical ResourceArbiter. Protocol resources must not retain model sessions or own another scheduler. Model semantics in model crates, model-neutral operators shared, physical backends own their resources. Elegant, simple, clear, intuitive Rust; favor zero-cost abstraction/direct hot paths, target measured major bottlenecks, reuse mature math. Preserve correct reusable primitives even when individual production selectors lose.
+
+Avoid overengineered test/evidence/pinning; meaningful focused checks, changed real consumers and assembled final gate, reuse accepted evidence where unchanged. Locked/offline builds; mandatory private isolation via existing scripts/native-gpu.py --require-private-network and explicit bwrap --unshare-net when needed; preserve original loopback setup, limits and admission. Account for observed free disk/memory and GPU owners. Do not purge unrelated caches. Use subagents for independent work where available with explicit boundaries.
+
+Aim for one substantial, coherent validated signed implementation checkpoint per user turn within ~30 minutes. At checkpoint update owning TODOs, current handoff and baseline; report actual completed work, exact commits, accepted scope, blockers, limitations and next unit; pause. No push without explicit instruction.
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 23c1a298..ef11ba4b 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -846,9 +846,16 @@ capability-gated multipart translations, original model-owned bilingual
 prompt and target projection, independent Spanish "Hola mundo" ->
 "Hello world" reference. Actual learned SDK: actual installed OpenAI SDK2.33.0 strict JSON {"text":"Hello world"}, exact independent English target and native input56/output8 usage; SDK completion378.481s, real learned test passed399.51s including retirement.
 Focused314/0/6 strict lint. Assembled: 2,596/0/112 (324 Rust suites, 698s), complete isolated gate passed.
-Next real synthesis source inventory or next ready modality. No
-natural-speech quality, TTS or streaming claim.
-Preserve the original runtime, admission and listener owner.
+OA-9A bounded text Realtime over original registration, semantic Runtime,
+worker and receipt. Explicit CPU Qwen eligibility, text-only conversation,
+native usage, complete/incomplete/failure/cancellation, joined retirement.
+Actual installed SDK2.33.0/websockets16.0 cached Qwen0.8B GGUF two turns exact
+native text/usage, both length-limited; focused62/0/0 strict lint,
+final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed. Corrected malformed generated AST
+terminal classification. No approved TTS/image generator/MiniLM source
+found; keep missing-media holds, advance genuinely qualified Realtime
+capabilities and OA-10 closeout. No natural-speech quality, voice,
+low-latency or physical GPU claim.
 
 - [ ] Close the [OpenAI-compatible serving iteration](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md):
   model catalog/router, OpenAI Chat/Responses and supported completion/
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index fa700f87..c759449a 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -13,19 +13,17 @@ Repository naming follows the short canonical vocabulary in
 concept rather than historical qualification shorthand.
 
 Cross-window continuation starts at [the canonical current handoff](../docs/CURRENT_HANDOFF.md).
-The latest [comprehensive takeover through OA-4B](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
-§§0–13 describes original architecture, accepted Phase 1/UX-P and serving
-OA-1–3/OA-4A/B, actual evidence, limitations and next coherent work.
-The [OA-4C takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA4C.md) is
-historical; read the live current handoff for accepted OA-4A–E
-and OA-5 current-capability text compatibility.
-Current unit: [OA-7 Audio](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-7--audio):
-OA-7A original cached Gemma 4 E2B waveform-to-language-token CPU reference
-and actual learned numerical parity passed; OA-7B shared original source
-and native audio-conditioned F32 decoder prefill/continuation parity passed.
-OA-7C native model prompt/Runtime transcription implemented and focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7D explicit capability-gated multipart transcription wire focused-qualified; actual learned SDK and assembled workspace gate passed. OA-7E native/source-supported translation and shared wire implemented, focused-qualified; actual learned SDK and assembled workspace gate passed. OA-6A/B/C workspace-qualified;
-MiniLM trained-source authorization/parity and built-in public eligibility
-remain open. No new model download.
+The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
+§§0–13 and Appendix F preserve original architecture, chronology, accepted
+work and the recovered OA-7E work. The
+[OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
+OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
+Current unit: [OA-9 Realtime](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-9--realtime-websocket).
+OA-9A native text Realtime over original Runtime, registration and receipt,
+actual installed SDK parity and focused lifecycle tests pass;
+final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+OA-6 trained MiniLM, OA-7 synthesis/streaming and OA-8 image generation
+require actual authorized source and capability acceptance. No new model download.
 OA-4 fully accepted after the serial resident lifecycle retry; OA-5
 focused/SDK/assembled qualified. Deeper M2 inspection stays optional and
 capability-bound. §10.2 records remaining packaging and physical
diff --git a/.agents/plans/TODO.md b/.agents/plans/TODO.md
index fba2a5c5..b590ddec 100644
--- a/.agents/plans/TODO.md
+++ b/.agents/plans/TODO.md
@@ -6,7 +6,7 @@ The historical queue narratives and P-level labels below preserve owner scopes,
 
 Current source, tests, and this queue are authoritative; Git retains retired history.
 Cross-window entrypoint: [CURRENT_HANDOFF.md](../docs/CURRENT_HANDOFF.md).
-Full takeover context: [FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md).
+Full takeover context: [FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), with the linked historical Phase 1 exit pack.
 The Phase 1 exit pack links the complete dated history, Phase 2.1
 UX-1 entry, original design and plan/open-work/Git inventories. The previous
 foundations pack remains historical; live source and owning TODOs are authoritative.
@@ -233,7 +233,7 @@ selected model performance/trend and reported layer placement
 acceptance (CPU/native/Firefox/HTTP, SDK listener, simultaneous transfers,
 actual CUDA layer/counters), full native link/launch and strict lint pass.
 Final assembled private-network gate on ad7a4178 passed 2,539 passed, zero failures, 109 explicit skips across 318 Rust suites; release Web/TUI/installer/scripts passed. UX-P accepted. Proceed to
-public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire focused-qualified, actual learned SDK and assembled workspace gate passed), then ordinary benchmarks and ordered performance phases.
+public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire actual learned SDK and assembled workspace gate passed; OA-9A native text Realtime actual SDK and focused lifecycle qualified, final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed). Missing qualified media/trained source remains explicit; close applicable serving, then ordinary benchmarks and ordered performance phases.
 Optional deeper profiling is not a blocker; see live handoff.
 General UMA/foreign backing, device-write host read, unqualified model/
 backend/media and other expansion holds remain explicit. Historical
diff --git a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
index cc54eafc..b7b0dca3 100644
--- a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
+++ b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
@@ -1735,14 +1735,40 @@ approved source cached, keep explicit blocker and advance ready work.
 
 ### OA-8 — Images
 
-Add generation/edit/variation over common image execution.
+Add generation/edit/variation over common image execution. No approved
+learned generator found in visible existing cache inventory; blocked on
+authorized actual source, not on a placeholder route.
 
 ### OA-9 — Realtime WebSocket
 
 Implement current OpenAI Realtime WebSocket event semantics over the common
 session/pipeline runtime.
 
-Do not add WebRTC in the same slice unless it is already trivial and required.
+**OA-9A (27 Nov): native text Realtime.** Same authenticated listener and
+WebSocket transport, registration capability captured at load and rechecked
+with original admission on each semantic streamed response. Ordinary CPU
+Qwen adapter explicitly eligible; default false otherwise. Original
+worker/receipt, no private decoder or scheduler. Bounded connection
+session/history and text-only settings, user message items, response
+creation, text deltas, actual usage, completion/cancellation/error events.
+Only valid stop-completed assistant text enters history. Length and failed
+or cancelled responses do not append assistant history. Original request
+cancels on disconnect/explicit cancel/shutdown. Session charge512 KiB,
+64 history items/32 KiB, <=8 KiB individual text,256 client events,
+existing frame/wire bounds and180s response deadline.
+Catalog reports actual capability. Actual SDK2.33.0/websockets16.0,
+cached Qwen0.8B GGUF two turns exact direct native text/usage/finish
+(19/8/27,27/8/35, both incomplete). Installed SDK event schema validated
+strictly; actual retirement, test22.59s. Focused62/0/0 strict lint;
+final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+OA-7E correction: malformed generated bilingual terminal is inference
+state failure rather than malformed source; length stays incomplete.
+
+Remaining: additional Realtime modes only for actually qualified
+capabilities; finite speech receipt alone cannot establish streaming
+ASR/VAD/TTS/voice. Refuse audio, tools, unsupported controls and
+resumption rather than simulate. Do not add WebRTC in the same slice
+unless it is already trivial and required.
 
 ### OA-10 — compatibility closeout
 
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index ef5d4fa4..4a245de2 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -264,6 +264,27 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   supported capability, no new model acquisition without authorization.
   No second source/runtime or fake text.
 
+### OA-9 — Realtime and remaining modalities
+
+- [x] OA-7E generated malformed bilingual terminal classification:
+  inference-state failure, explicit length still incomplete.
+- [ ] OA-8 actual generation/edit/variation: no eligible approved learned
+  generator found in visible existing source inventory. No acquisition.
+- [x] OA-9A text Realtime implementation: original authenticated
+  WebSocket transport, explicit captured registration eligibility
+  (ordinary CPU Qwen only), per-turn recheck, original semantic Runtime
+  and receipt; bounded session history/controls, exact usage, deltas,
+  stop/length/failure/cancel, stale refusal and joined retirement.
+  Controlled real sockets and focused62/0/0 strict lint.
+- [x] OA-9A actual installed SDK2.33.0/websockets16.0, cached Qwen0.8B
+  GGUF, strict event schema and exact two-turn native text/usage/finish
+  parity (19/8/27,27/8/35 both incomplete), actual retirement22.59s.
+- [x] OA-9A final assembled workspace gate: 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+- [ ] Remaining OA-9: additional actual qualified modes only; no implicit
+  streaming ASR/voice from finite speech, no audio/tool/VAD simulation
+  or WebRTC claim. Then OA-10 applicable endpoint matrix/SDK/lifecycle
+  closeout with explicit missing capability rows.
+
 ### Current continuation — 22 Nov 2026
 
 - [x] Fresh baseline capture is complete and canonicalized in
```

### 3ce1d39b fix(serving): close out qualified OpenAI compatibility surface

```text
3ce1d39b6befad95190ac56c9346d5a9f067f336
2026-11-27T13:40:28Z
fix(serving): close out qualified OpenAI compatibility surface

Correct cold protocol markers and CLI help, safe multipart and Realtime diagnostics, and document actual eligible routes. Actual installed SDK object/refusal audit and resident CLI/Realtime lifecycle pass. Full private-network workspace gate: 2603 passed, zero failed, 112 explicit skips. Missing model/media qualifications remain open.

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/TODO.md
M	.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
M	.agents/plans/serving-and-speculation/TODO.md
M	crates/zerogravity-cli/src/serve/mod.rs
M	crates/zerogravity-cli/tests/cli.rs
M	crates/zerogravity-cli/tests/fixtures/responses_sdk.py
M	crates/zerogravity-engine/src/router/error.rs
M	crates/zerogravity-serving/src/http.rs
M	crates/zerogravity-serving/src/http/realtime.rs
M	crates/zerogravity-serving/src/openai.rs
M	crates/zerogravity-serving/src/responses.rs
M	crates/zerogravity-serving/src/server.rs
M	crates/zerogravity-serving/src/server/tests.rs
M	crates/zerogravity-serving/src/server/websocket_tests/realtime.rs
M	crates/zerogravity-serving/tests/cold_server.rs
M	docs/CLI.md
A	docs/OPENAI.md
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index a91ca24d..80c71a67 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,16 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 27 Nov — OA-10 supported-capability compatibility closeout
+
+Cold protocol family markers, CLI help and canonical endpoint matrix
+corrected. Safe HTTP Content-Type message and Realtime operational
+error observation; original runtime and inference math unchanged.
+Focused63/0/0 strict lint, real refusal and lifecycle sockets.
+SDK and changed consumers: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
+Final assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+No new physical GPU performance or learned media qualification.
+
 ## 27 Nov — OA-9A native text Realtime
 
 Original semantic Runtime/registration/receipt over existing WebSocket
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index d13a3fd8..27788783 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,51 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — OA-9A native text Realtime (27 Nov)
+### Current checkpoint — OA-10 supported-capability compatibility closeout (27 Nov)
+
+Started at clean signed 4735621b (OA-9A); previous assembled gate
+2,597/0/112 and actual learned/SDK receipts retained. Remaining native
+speech is finite, not streaming voice. No eligible TTS/image generation
+or trained MiniLM source found in previous approved inventory; no new
+acquisition. Close out actual supported protocols, not pretend full
+cloud feature coverage.
+
+Cold Endpoint::require_implemented now describes implemented protocol
+families, including Responses/Conversations, Embeddings, finite speech
+and text Realtime; synthesis/images refuse. Actual model capability
+and admission remain in original registration. Updated serve help and
+one canonical user-facing [endpoint matrix](../../docs/OPENAI.md);
+root README untouched. Public unsupported_media_type now correctly
+describes both JSON and multipart, same code/status. Realtime errors
+feed original safe operational observer; no diagnostic details in the
+standard Realtime event schema even with HTTP details enabled. Default
+HTTP errors/objects and caller vs server correlation remain explicit.
+Real socket refusal tests cover unavailable speech/image/cloud routes,
+wrong audio Content-Type, authentication, unique server IDs and no
+inference admission. Existing lifecycle test verifies safe Realtime
+error observations. Focused63/0/0 strict lint.
+
+Actual SDK object audit and changed consumers: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
+Final assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+First SDK audit stopped on the documented boolean Response.store field,
+which SDK2.33.0 accepts as an extra despite its omission in the generated
+Response class. Official Responses wire examples include it. Retained
+existing storage semantics; narrowly corrected the audit (no source
+relaxation). Retry passed full actual model SDK object checks, replay,
+cancellation, CLI/native/attached-Web lifecycle and Realtime parity.
+Logs target/oa10-focused.log, target/oa10-sdk.log (initial audit failure),
+target/oa10-sdk-retry.log, target/oa10-assembled.log.
+Prior OA-6C/7D/7E actual installed SDK media evidence retained: no
+change to learned execution or wire success projection. Trained MiniLM
+and native-only Gemma public promotion stay unqualified; no voice/TTS,
+image generation, WebRTC, general media, tools or structured-output grant.
+
+Next: ordinary public serving and benchmark acceptance with actual
+supported text CLI/SDK, stable matched workload and explicit metrics;
+then ROCm/vLLM, CUDA/vLLM, Vulkan and optional compiled providers in
+the ordered plan. Do not wait on unauthorized acquisition.
+
+### Prior checkpoint — OA-9A native text Realtime (27 Nov)
 
 Recovered signed OA-7E 1585b579, complete 2,596/0/112 assembled gate.
 No approved trained TTS, image-generation or MiniLM source found in the
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index ef11ba4b..e7739b6f 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -853,11 +853,14 @@ Actual installed SDK2.33.0/websockets16.0 cached Qwen0.8B GGUF two turns exact
 native text/usage, both length-limited; focused62/0/0 strict lint,
 final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed. Corrected malformed generated AST
 terminal classification. No approved TTS/image generator/MiniLM source
-found; keep missing-media holds, advance genuinely qualified Realtime
-capabilities and OA-10 closeout. No natural-speech quality, voice,
-low-latency or physical GPU claim.
-
-- [ ] Close the [OpenAI-compatible serving iteration](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md):
+found; keep missing-media holds. OA-10 supported-capability closeout
+corrects cold markers, help, standard safe errors and actual refusal
+behavior; canonical [endpoint matrix](../../docs/OPENAI.md), focused63/0/0
+strict lint. SDK audit passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s); assembled 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+Next ordinary public serving/benchmark acceptance. No natural-speech
+quality, voice, low-latency or physical GPU claim.
+
+- [x] Close the [OpenAI-compatible serving iteration](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md) for actually qualified capabilities:
   model catalog/router, OpenAI Chat/Responses and supported completion/
   embedding/tool/structured-output contracts, usage, errors, JSON/SSE,
   streaming/cancellation/timeout/backpressure and real concurrent requests.
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index c759449a..c9581dc7 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,10 +18,12 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-Current unit: [OA-9 Realtime](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-9--realtime-websocket).
-OA-9A native text Realtime over original Runtime, registration and receipt,
-actual installed SDK parity and focused lifecycle tests pass;
-final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed.
+Current unit: ordinary public serving/benchmark acceptance after [OA-10 compatibility closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
+OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
+cold endpoint markers/help, documented actual supported routes and
+capability limits, and focused-qualified safe error/refusal behavior.
+SDK audit: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s). Assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+Next ordinary public serving/benchmark acceptance.
 OA-6 trained MiniLM, OA-7 synthesis/streaming and OA-8 image generation
 require actual authorized source and capability acceptance. No new model download.
 OA-4 fully accepted after the serial resident lifecycle retry; OA-5
diff --git a/.agents/plans/TODO.md b/.agents/plans/TODO.md
index b590ddec..ead5ac50 100644
--- a/.agents/plans/TODO.md
+++ b/.agents/plans/TODO.md
@@ -233,7 +233,7 @@ selected model performance/trend and reported layer placement
 acceptance (CPU/native/Firefox/HTTP, SDK listener, simultaneous transfers,
 actual CUDA layer/counters), full native link/launch and strict lint pass.
 Final assembled private-network gate on ad7a4178 passed 2,539 passed, zero failures, 109 explicit skips across 318 Rust suites; release Web/TUI/installer/scripts passed. UX-P accepted. Proceed to
-public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire actual learned SDK and assembled workspace gate passed; OA-9A native text Realtime actual SDK and focused lifecycle qualified, final assembled 2,597/0/112 (326 Rust suites, 546s), complete isolated gate passed). Missing qualified media/trained source remains explicit; close applicable serving, then ordinary benchmarks and ordered performance phases.
+public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire actual learned SDK and assembled workspace gate passed; OA-9A native text Realtime accepted at 4735621b; OA-10 supported-surface audit focused-qualified, SDK passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s) and assembled 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed). Missing qualified media/trained source remains explicit; close applicable serving, then ordinary benchmarks and ordered performance phases.
 Optional deeper profiling is not a blocker; see live handoff.
 General UMA/foreign backing, device-write host read, unqualified model/
 backend/media and other expansion holds remain explicit. Historical
diff --git a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
index b7b0dca3..a661f4b8 100644
--- a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
+++ b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
@@ -1026,25 +1026,10 @@ public control.
 
 ## 29. Compatibility matrix
 
-Maintain one concise table in serving documentation.
-
-Example structure:
-
-| Family | Wire compatibility | Runtime capability | Status |
-| --- | --- | --- | --- |
-| Models | GET list/retrieve | loaded registry | complete |
-| Responses text | request/stream/store | text generation | complete |
-| Chat | request/stream | chat generation | complete |
-| Completions | request/stream | text generation | complete |
-| Embeddings | request/response | embeddings | pending |
-| Audio transcription | multipart/response | ASR | pending |
-| Speech | request/audio | TTS | pending |
-| Images | multipart/JSON | image model | pending |
-| Realtime WS | event grammar | realtime pipeline | pending |
-
-Wire support and runtime support are separate columns.
-
-This prevents "route parses" from being mistaken for "feature works."
+The canonical user-facing [endpoint matrix](../../../docs/OPENAI.md)
+distinguishes implemented wire adapters from actually qualified model
+execution. The native runtime and registration remain the capability
+authority. Do not duplicate the matrix as another task ledger.
 
 ---
 
@@ -1772,16 +1757,29 @@ unless it is already trivial and required.
 
 ### OA-10 — compatibility closeout
 
-Run:
-
-- concise endpoint matrix;
-- official SDK smokes;
-- shutdown/cancellation;
-- standard-object audit for accidental ZeroGravity fields;
-- docs/help updates.
-
-Retire duplicated bootstrap transport paths only after equivalent bounded
-behavior is established.
+**OA-10 (27 Nov): supported-capability closeout.** Corrected stale cold
+Responses/Embeddings route availability and extended existing endpoint
+family declarations without changing runtime eligibility. Updated CLI
+help and published the canonical supported/blocked matrix in
+[docs/OPENAI.md](../../../docs/OPENAI.md). Fixed public Content-Type
+message for multipart vs JSON, preserving code/status. Realtime errors
+now use the same safe operational observer as HTTP/SSE; no private
+diagnostic fields in standard Realtime events. Focused63/0/0, strict lint;
+socket tests prove missing media/cloud routes refuse before inference,
+server-generated correlation IDs, safe errors and retirement.
+Actual SDK object audit and changed consumers: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
+Final assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+
+Keep trained MiniLM, natural/general speech, synthesis, image generation,
+additional Realtime/media, structured output and tools open until their
+actual model/runtime capability is qualified. No synthetic stand-in or
+implicit download. Existing explicit legacy metrics/diagnostic contracts
+remain opt-in; normal SDK objects do not require extensions.
+The original HTTP transport remains the sole listener; no duplicate
+bootstrap server to retire.
+
+Next: ordinary public serving/benchmark acceptance through existing
+CLI/SDK, then ordered ROCm, CUDA and Vulkan performance campaigns.
 
 ---
 
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index 4a245de2..4cecdeaa 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -285,6 +285,22 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   or WebRTC claim. Then OA-10 applicable endpoint matrix/SDK/lifecycle
   closeout with explicit missing capability rows.
 
+### OA-10 — Supported-capability compatibility closeout
+
+- [x] Correct stale protocol-family markers; cold adapter availability is
+  not loaded-model eligibility. Update serve help and publish one concise
+  actual matrix at ../../../docs/OPENAI.md.
+- [x] Public error/standard wire audit: accurate content-type message,
+  Realtime safe operational observer, no diagnostic extensions in normal
+  objects, explicit unavailable media/cloud refusal before inference,
+  server-generated IDs and joined retirement. Focused63/0/0 strict lint.
+- [x] Official SDK standard-object audit and changed real consumers:
+  passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s).
+- [x] Final assembled workspace gate: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
+- [ ] Independent qualified model/media expansion remains in owning
+  queues; do not block ordinary supported text serving benchmarks on
+  unauthorized acquisition or unimplemented capabilities.
+
 ### Current continuation — 22 Nov 2026
 
 - [x] Fresh baseline capture is complete and canonicalized in
diff --git a/docs/CLI.md b/docs/CLI.md
index 69b26d1e..0570899d 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -214,10 +214,13 @@ Control authentication is independent of optional inference API
 authentication. Closing an attached browser does not stop the native host.
 Ctrl-C stops the foreground host and joins its work.
 
-Serving requires the serve feature and a qualified model route. The existing
-local API exposes health, model listing, text completions and chat completions;
-unsupported routes, models, parameters and backends refuse. It is loopback
-only at this checkpoint; optional `ZEROGRAVITY_API_KEY` protects inference.
+Serving requires the serve feature and an eligible loaded model route.
+The local API supports Models, Responses and conversation resources,
+Chat/legacy Completions, capability-gated embeddings and finite speech,
+and qualified text Realtime. Unsupported routes, models, parameters and
+backends refuse. It is loopback-only; optional `ZEROGRAVITY_API_KEY` protects
+inference. See the [OpenAI-compatible inference guide](OPENAI.md) for the
+actual endpoint matrix, model qualification boundaries and SDK example.
 Public serving compatibility and performance qualification are separate work.
 
 ### Error diagnostics
diff --git a/docs/OPENAI.md b/docs/OPENAI.md
new file mode 100644
index 00000000..0825e768
--- /dev/null
+++ b/docs/OPENAI.md
@@ -0,0 +1,138 @@
+# Local OpenAI-compatible inference
+
+ZeroGravity exposes a bounded, capability-gated subset of the OpenAI
+inference API. Protocol adapters are not model capabilities: loading a text
+model does not grant embeddings, speech or image generation. Discovery and
+admission resolve the actual ready registration. No inference request
+downloads a model or silently changes backend.
+
+## Start a local server
+
+Build with the `serve` feature and an appropriate native model/backend.
+For an already available compatible GGUF:
+
+```sh
+zerogravity serve --model local=./model.gguf --listen 127.0.0.1:8000
+```
+
+The same runtime can be embedded through the Rust SDK's
+`Runtime::server()` / `serving::ServerBuilder`. The CLI, SDK and local
+control UI share the original model and resource owners. Cold
+`serving::openai::Endpoint::require_implemented()` reports protocol-family
+availability only; it does not establish a loaded model, listener or
+qualified execution.
+
+The inference listener is loopback-only. Set `ZEROGRAVITY_API_KEY` before
+starting it to require bearer authentication. Control Web authentication is
+separate. For untrusted remote access a separately secured proxy and
+deployment policy are needed; this is not a hosted multi-tenant service.
+
+```python
+from openai import OpenAI
+
+client = OpenAI(
+    base_url="http://127.0.0.1:8000/v1",
+    api_key="local-key",  # use the configured key when authentication is enabled
+)
+models = client.models.list()
+response = client.responses.create(
+    model="local", input="Explain resource ownership briefly.",
+    store=False, temperature=0, max_output_tokens=64,
+)
+print(response.output_text)
+```
+
+## Supported surface
+
+The scope below is the qualified subset as of the November 27, 2026
+compatibility closeout. Wire support and learned-model qualification are
+separate.
+
+| Family | Routes and supported wire behavior | Actual execution / qualification |
+| --- | --- | --- |
+| Health | GET `/health` | Native diagnostic object, not an OpenAI object |
+| Models | GET `/v1/models`, GET `/v1/models/{id}` | Ready served aliases; no remote or cache search |
+| Responses | POST `/v1/responses`; text JSON/SSE, foreground and background, exact input count at POST `/v1/responses/input_tokens` | Original semantic text/template/receipt; actual cached Qwen SDK parity |
+| Response resources | GET/DELETE `/v1/responses/{id}`; POST `.../cancel`; GET `.../input_items`; bounded background stream replay | Listener-local records; cancellation only for eligible background work |
+| Conversations | POST `/v1/conversations`; GET/POST/DELETE `.../{id}`; GET/POST `.../{id}/items`; GET/DELETE `.../items/{item_id}` | Bounded text context, pagination and atomic terminal append; no retained decoder |
+| Chat Completions | POST `/v1/chat/completions`; ordered text messages, JSON/SSE and optional final usage | Qualified text routes, actual SDK parity |
+| Legacy Completions | POST `/v1/completions`; single raw text prompt, JSON/SSE and optional final usage | Same original text runtime |
+| Embeddings | POST `/v1/embeddings`; string/strings or ID sequence/sequences; float or little-endian F32 base64 | Explicit eligible encoder adapters; source-bound synthetic BERT fixture + actual SDK; trained MiniLM parity and built-in public eligibility open |
+| Transcriptions | POST `/v1/audio/transcriptions`; multipart WAV, JSON or text | Explicit eligible speech adapter; actual learned Gemma 4 E2B synthesized-utterance reference and SDK test; built-in candidate native-only |
+| Translations | POST `/v1/audio/translations`; multipart WAV, English target JSON or text | Separately eligible translation adapter; actual learned Spanish-to-English synthesized-utterance reference and SDK test; built-in candidate native-only |
+| Realtime | WebSocket `/v1/realtime?model={id}`; text session update, user item creation, response generation/deltas/done/cancel | Explicit eligible ordinary CPU Qwen text route; actual SDK/native parity and controlled lifecycle tests |
+| Speech synthesis | POST `/v1/audio/speech` | Unsupported; no qualified learned synthesizer |
+| Images | POST `/v1/images/generations`, `/edits`, `/variations` (under `/v1/images`) | Unsupported; no qualified learned image generator |
+| Voice Realtime / WebRTC | Audio buffers, VAD, voice output, calls/client secrets, WebRTC | Unsupported; finite speech tasks are not a streaming voice pipeline |
+
+### Text, resources and bounds
+
+Ordinary supported text uses deterministic greedy execution and the
+selected model's own tokenizer/template. Raw legacy completions and typed
+chat input are distinct. Responses supports the accepted text items,
+instructions, metadata, conversation and previous-response references.
+Unsupported active sampling, structured output, tools, hosted tools,
+reasoning controls, arbitrary media, logprobs and other unsupported
+parameters refuse rather than being silently ignored. Neutral accepted
+controls do not grant additional capabilities. Input counts and terminal
+usage reflect the actual selected model; length-limited generation is
+reported as incomplete or `finish_reason: "length"`, not a complete answer.
+
+Protocol records are bounded by count, bytes, expiry and the original host
+admission. They are listener-local, not durable model state or KV sessions.
+`store: false` avoids ordinary foreground retention; a background operation
+may need a bounded temporary polling/replay record. Conversations retain
+only the accepted protocol items and append after the original terminal
+receipt. Cancel, disconnect, listener shutdown and retirement use the
+original request owner. Background work that is explicitly listener-owned
+survives its creation connection and is joined at shutdown.
+
+### Speech and Realtime
+
+Finite speech accepts RIFF/WAVE PCM16 little-endian mono at 16 kHz, within
+both transport and model limits. Only JSON or plain text is supported;
+custom language/prompt, nonzero temperature, timestamps, diarization,
+arbitrary codecs and streaming refuse. English translation returns only
+the validated target text. JSON translation follows the SDK Translation
+schema (text only); internal accounting retains the actual generated source,
+target and stop tokens. A length terminal refuses as incomplete.
+
+Text Realtime is a single connection-local conversation with bounded
+history, one active response and explicit cancellation. Sessions select
+one exact registered model; no silent retarget after replacement. Only
+completed valid assistant turns enter the local history. Cancelled,
+failed and length-limited turns do not append assistant history. Session
+settings and output are text-only; this is not voice, VAD, session
+resumption or a latency guarantee. See the SDK's `realtime.connect`
+with the same local base URL and a qualified model alias.
+
+### Compatibility and diagnostics
+
+The existing listener bounds HTTP/1.1 bodies, headers, connections,
+multipart parts, frames, output and lifetimes. JSON/SSE and Realtime
+project the original typed receipts. Ordinary objects contain no
+ZeroGravity-specific required fields; unsupported requests receive an
+OpenAI-shaped error with a safe message, stable code and parameter when
+available. Accepted HTTP requests have server-generated correlation IDs.
+Existing opt-in legacy token metrics retain their explicit correlation
+and observation contract; do not enable these extensions for ordinary
+SDK interoperability.
+
+`/health` and native control diagnostics expose ZeroGravity observations.
+Trusted authenticated HTTP/SSE diagnostics and per-request token metrics
+are explicit opt-ins (see [CLI error diagnostics](CLI.md#error-diagnostics)).
+Realtime events retain their standard safe shape even when HTTP diagnostic
+details are enabled; safe error metadata still reaches the operational
+observer. Diagnostic error responses and operational events do not leak raw prompts,
+credentials or arbitrary failure causes by default.
+
+Qualification is against installed OpenAI Python SDK 2.33.0 and the
+specific tested native sources/adapters, not every OpenAI parameter or
+all SDK versions. The [official Responses wire examples](https://developers.openai.com/api/reference/resources/responses/methods/create)
+include the boolean `store` field even though that SDK's generated Response
+class omits it; the actual store contract remains explicit. The legacy
+Completions SDK's strict schema excludes null nonterminal finish reasons;
+ordinary streaming client behavior is qualified with explicit event
+assertions. General natural-speech accuracy,
+trained embeddings, image/voice capabilities and optimized physical
+performance remain separate acceptance work.
```

### 02b4fbb2 feat(bench): qualify ordinary Responses serving and close Phase 2

```text
02b4fbb21262cf599df7c6fb774b759c5c377081
2026-11-27T14:57:38Z
feat(bench): qualify ordinary Responses serving and close Phase 2

Reuse bounded SSE benchmark, paired comparison and matrix across supported text routes. Validate actual terminal usage/identity/output, preserve clock semantics. Actual CPU Qwen canonical listener twice 16/16 exact output and usage parity, native peak2 and joined retirement. Complete isolated gate 2603 passed, 0 failed, 112 explicit skips. Next ordered ROCm parity.

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/TODO.md
M	.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
M	.agents/plans/serving-and-speculation/TODO.md
M	docs/CLI.md
M	docs/OPENAI.md
M	tools/serve-bench.py
M	tools/serve-compare.py
M	tools/serve-matrix.py
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 80c71a67..57c3492a 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,22 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 27 Nov — ordinary serving benchmark (functional CPU acceptance)
+
+Public tools/serve-bench.py over the ordinary canonical CPU listener
+on existing Qwen0.8B GGUF: 2 workers x1 active, context128/output8,
+pending8/host8192MiB, 4 distinct open-loop t0 prompts per cell.
+Chat C1/C2, Responses C2 and exact preframed Completions C2: each
+4/4, 58/32/90 input/output/total, all length-limited, exact per-item
+output digest/usage/finish. Wall12.81240/9.78989/9.85002/9.86047s;
+reported output tok/s2.4976/3.2687/3.2487/3.2453. Native peak1/2,
+16 registration completions,128 scheduler output tokens and full
+request/listener retirement. This is functional CPU interface evidence,
+not optimized GPU/vLLM performance or independent numerical parity.
+First harness corrected step-counter vs request-counter interpretation.
+Source-free benchmark/comparison/lifecycle/matrix pass; final
+2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
+
 ## 27 Nov — OA-10 supported-capability compatibility closeout
 
 Cold protocol family markers, CLI help and canonical endpoint matrix
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 27788783..7dc2c28e 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,73 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — OA-10 supported-capability compatibility closeout (27 Nov)
+### Current checkpoint — ordinary serving benchmark / bounded Phase 2 exit (27 Nov)
+
+Started at clean signed 3ce1d39b (OA-10). Extended existing
+tools/serve-bench.py, not a new benchmark runtime. One bounded SSE
+reader (event/line 1 MiB, stream 16 MiB, existing 2048-event limit),
+explicit Responses stateless single assistant text request, sequence,
+model/response/item identity and terminal text/usage validation.
+Length-limited terminal counted as successful transport completion,
+separately reported. Failure/cancel/unsupported or truncated streams
+never yield successful output digests. All routes normalize actual
+input/output/total/cached usage; missing legacy input fields stay null.
+Existing client clocks, offered-work accounting, token trace and
+optional legacy token-ID metrics remain distinct; Responses refuses
+legacy token-ID extension. Comparator applies same request kind to
+both providers/warmups and compares normalized input/output/total
+and finish. Report notes input/total completeness; cached counts are
+not required equal. Matrix carries route metadata; default chat
+unchanged. Source-free benchmark/comparator/owned-lifecycle/matrix
+self-tests pass.
+
+Actual ordinary CLI release CPU Qwen3.5-0.8B cached GGUF on L5,
+canonical serve --offline, --backend cpu --device cpu:0, two workers,
+active_per_worker1, context128/output8, pending8/host8192MiB,
+one prepared owner aliases primary/alias. Private loopback and bearer.
+Existing public tool CLI drives four varied prompts, open-loop burst
+at t0, same max_tokens8. Raw Completions uses explicitly supplied
+previously accepted one-user Qwen template for a matched fixture;
+the generic benchmark never renders templates. Chat C1/C2,
+Responses C2, preframed Completions C2 all 4/4, exact per-request
+output SHA256, input/output/total usage and finish parity. Each cell
+58 input/32 output/90 total, all length-limited, 16 successful
+requests, 128 output tokens. Offered-window output tok/s:
+2.4976/3.2687/3.2487/3.2453; wall12.81240/9.78989/9.85002/9.86047s,
+respectively. Native peak1 then2, registration completed_requests
+4/8/12/16, scheduler actual output counter deltas32 each; all
+request readers, active/pending/in-progress retired, owned SIGTERM
+joined HTTP/worker and socket refused after exit. No performance
+comparison or token ITL from SSE; only functional CPU qualification.
+First real harness mistakenly asserted scheduler attempted/completed
+steps as request counts (36 steps for 4 requests); corrected to
+registration performance completed_requests, retained failure log
+and repeated without changing production inference.
+
+Evidence: target/ordinary-bench-focused.log, target/ordinary-bench-live.py
+(run-local driver, not a second product benchmark), target/ordinary-bench-live-1.log
+(initial harness assertion), target/ordinary-bench-live-2.log and
+target/ordinary-bench-live-2/{invocation,initial-health,workload,raw,
+chat-c1,chat-c2,responses-c2,completions-c2,*-settled}.json.
+Final source-free and native recheck passed (61.022s), again all
+16/16 exact per-item output/usage/finish with native peak2 and joined
+retirement. Logs target/ordinary-bench-final-live.log and
+target/ordinary-bench-live-final/ (same reports). Full assembled
+2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
+User-facing instructions in docs/OPENAI.md. Root README unchanged.
+
+Bounded Phase 2 scope: shared CLI/TUI/Web/control/serving and actual
+public benchmark path. Previous accepted lifecycle, multiple admitted
+models/aliases, qualified pipeline routes and trusted prefix-sharing
+scope remain authoritative. No hosted multi-tenant, arbitrary pipeline
+execution, new trained-model/media or provider claim. Those expansion
+holds remain in owning plans. Next Phase 3 ROCm on X2 (gfx1151), fresh
+matched vLLM original-source 0.8B/2B/27B baseline and native gap;
+L5 only source authoring, exact commit bundle to X2 for execution.
+Reuse current correctness/resource/ownership contracts and the
+optimized vLLM recipe; do not revive superseded baselines.
+
+### Prior checkpoint — OA-10 supported-capability compatibility closeout (27 Nov)
 
 Started at clean signed 4735621b (OA-9A); previous assembled gate
 2,597/0/112 and actual learned/SDK receipts retained. Remaining native
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index e7739b6f..e0534dfa 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -857,21 +857,30 @@ found; keep missing-media holds. OA-10 supported-capability closeout
 corrects cold markers, help, standard safe errors and actual refusal
 behavior; canonical [endpoint matrix](../../docs/OPENAI.md), focused63/0/0
 strict lint. SDK audit passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s); assembled 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
-Next ordinary public serving/benchmark acceptance. No natural-speech
-quality, voice, low-latency or physical GPU claim.
+Ordinary benchmark acceptance: existing serve-bench/compare/matrix
+support Responses/Chat/raw Completions, same workloads and normalized
+actual usage, strict terminal SSE validation. Actual cached ordinary CPU
+Qwen0.8B canonical listener,2x1 workers,128 context/8 output,
+4 varied t0 arrivals per cell, Chat C1/C2, Responses C2, matched raw
+Completions C2 all4/4 exact output/usage/finish; 16 total completed,
+native peak2, request/listener retirement. Functional CPU only;
+no natural-speech, voice, true token ITL or physical GPU parity claim.
+Final 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
 
 - [x] Close the [OpenAI-compatible serving iteration](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md) for actually qualified capabilities:
   model catalog/router, OpenAI Chat/Responses and supported completion/
   embedding/tool/structured-output contracts, usage, errors, JSON/SSE,
   streaming/cancellation/timeout/backpressure and real concurrent requests.
   Unsupported tasks/options must refuse rather than simulate compatibility.
-- [ ] Preserve a separate control surface and inference API with typed
-  configuration, explicit route/tenant scope, model lifecycle and shared
-  scheduling. Add future WebSocket/WebRTC/media endpoints through the
-  existing task contracts; do not wait on unimplemented media models.
-- [ ] Establish ordinary public CLI/SDK/server benchmark invocation,
+- [x] Preserve the separate control surface and inference API with typed
+  configuration, explicit route/trusted sharing scope, model lifecycle and
+  shared scheduling for the qualified scope. Future WebRTC/media/hosted
+  tenancy remain capability-gated expansion through existing task contracts.
+- [x] Establish ordinary public CLI/SDK/server benchmark invocation,
   effective config and end-to-end metrics, not a qualification-only serving
-  process. Retain one process/multiple model instances and pipeline routing.
+  process. Retain one process/multiple model instances and qualified
+  pipeline routing. Actual native/SDK lifecycle and benchmark pass;
+  final assembled gate passed.
 
 **Exit:** ordinary one-line run/serve; coherent model/device/config lifecycle;
 both TUI and Web use one control model and real owner events; public serving
@@ -882,6 +891,14 @@ Owners: [CLI/device routing](cli-device-routing/TODO.md),
 [serving](serving-and-speculation/TODO.md),
 [platform](platform-and-release/TODO.md).
 
+**Bounded Phase 2 accepted (27 Nov).** Ordinary qualified CLI/TUI/Web,
+control/serving, SDK and public benchmark paths passed. The actual
+benchmark recheck and complete isolated gate establish the supported
+interface/lifecycle exit. Future model/media, hosted tenancy and general
+pipeline/backend expansion remain in their owning plans, not implicit
+acceptance. Proceed to Phase 3; no optimized GPU/vLLM result inferred
+from functional CPU benchmark evidence.
+
 ## 3. ROCm — match vLLM first
 
 Use X2 (gfx1151) as the first measured performance target, then other qualified
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index c9581dc7..c00b7b75 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,12 +18,15 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-Current unit: ordinary public serving/benchmark acceptance after [OA-10 compatibility closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
+Current unit: [Phase 3 ROCm parity](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
 OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
 cold endpoint markers/help, documented actual supported routes and
 capability limits, and focused-qualified safe error/refusal behavior.
 SDK audit: passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s). Assembled: 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed.
-Next ordinary public serving/benchmark acceptance.
+Ordinary public benchmark: actual CPU Qwen0.8B canonical listener,
+all three routes exact native output/usage/finish,16/16 and native
+peak2; source-free benchmark/comparator/lifecycle/matrix pass.
+Final 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed. Next ordered ROCm on X2.
 OA-6 trained MiniLM, OA-7 synthesis/streaming and OA-8 image generation
 require actual authorized source and capability acceptance. No new model download.
 OA-4 fully accepted after the serial resident lifecycle retry; OA-5
diff --git a/.agents/plans/TODO.md b/.agents/plans/TODO.md
index ead5ac50..e38090cb 100644
--- a/.agents/plans/TODO.md
+++ b/.agents/plans/TODO.md
@@ -233,7 +233,7 @@ selected model performance/trend and reported layer placement
 acceptance (CPU/native/Firefox/HTTP, SDK listener, simultaneous transfers,
 actual CUDA layer/counters), full native link/launch and strict lint pass.
 Final assembled private-network gate on ad7a4178 passed 2,539 passed, zero failures, 109 explicit skips across 318 Rust suites; release Web/TUI/installer/scripts passed. UX-P accepted. Proceed to
-public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire actual learned SDK and assembled workspace gate passed; OA-9A native text Realtime accepted at 4735621b; OA-10 supported-surface audit focused-qualified, SDK passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s) and assembled 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed). Missing qualified media/trained source remains explicit; close applicable serving, then ordinary benchmarks and ordered performance phases.
+public serving (OA-1–5 accepted for actual supported text capabilities; OA-6A native BERT candidate workspace-qualified; OA-6B shared Runtime/SDK workspace-qualified; OA-6C capability-gated wire workspace-qualified; trained-source authorization/parity and built-in eligibility remain; OA-7A/B cached Gemma4 audio encoder and shared original-source audio-conditioned decoder parity passed, OA-7C native transcription implemented, independent synthesized speech reference pass; actual learned SDK and assembled workspace gate passed; OA-7D gated multipart transcription wire focused-qualified, actual learned SDK and assembled workspace gate passed; OA-7E native/source-supported AST and shared wire actual learned SDK and assembled workspace gate passed; OA-9A native text Realtime accepted at 4735621b; OA-10 supported-surface audit focused-qualified, SDK passed (installed SDK2.33.0, cached CLI/native/attached-Web 125.30s, Realtime 20.05s) and assembled 2,603/0/112 (326 Rust suites, 463s), complete isolated gate passed). Missing qualified media/trained source remains explicit; close applicable serving, ordinary benchmark all three public routes actual CPU 16/16 exact parity and native peak2, final 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed; proceed to ordered ROCm/CUDA/Vulkan performance phases.
 Optional deeper profiling is not a blocker; see live handoff.
 General UMA/foreign backing, device-write host read, unqualified model/
 backend/media and other expansion holds remain explicit. Historical
diff --git a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
index a661f4b8..90ab629e 100644
--- a/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
+++ b/.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md
@@ -1778,8 +1778,14 @@ remain opt-in; normal SDK objects do not require extensions.
 The original HTTP transport remains the sole listener; no duplicate
 bootstrap server to retire.
 
-Next: ordinary public serving/benchmark acceptance through existing
-CLI/SDK, then ordered ROCm, CUDA and Vulkan performance campaigns.
+Ordinary public serving benchmark now uses the existing CLI and tools
+with a common Responses/Chat/raw Completions route selection, bounded
+SSE terminal checks and normalized actual usage. Actual Qwen0.8B
+CPU same owner/two aliases,16/16 over C1/C2 matched text routes,
+exact output/usage/finish and native peak2/retirement; functional
+acceptance only. Final 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
+See [ordinary benchmark instructions](../../../docs/OPENAI.md#ordinary-serving-benchmarks).
+Next ordered ROCm, CUDA and Vulkan performance campaigns.
 
 ---
 
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index 4cecdeaa..b3ff0bdf 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -301,6 +301,24 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   queues; do not block ordinary supported text serving benchmarks on
   unauthorized acquisition or unimplemented capabilities.
 
+### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
+
+- [x] Extend existing ordinary benchmark, comparator and matrix to
+  Responses single-text SSE with exact terminal validation; normalize
+  usage for all three routes, keep absent legacy counts unknown and
+  preserve the original metrics/clock distinctions. Document user CLI.
+  Source-free benchmark/comparator/owned-lifecycle/matrix pass.
+- [x] Actual canonical CPU listener with existing Qwen0.8B GGUF,
+  two aliases/one owner,2 workers x1 active, context128/output8.
+  Four varied t0 requests per cell; Chat C1/C2, Responses C2 and
+  explicitly preframed Completions C2 exact output/usage/finish;
+ 16/16,128 output tokens, native peak2, joined retirement. Initial
+ harness corrected scheduler-step versus registration request counts.
+- [x] Final assembled gate: 2,603/0/112 (326 Rust suites, 235s), complete isolated gate passed.
+- [ ] Phase 3 fresh matched optimized ROCm/vLLM original-source
+  0.8B/2B/27B campaigns; L5 authoring, X2 execution only. Missing
+  media/encoder qualification remains separate, no acquisition.
+
 ### Current continuation — 22 Nov 2026
 
 - [x] Fresh baseline capture is complete and canonicalized in
diff --git a/docs/CLI.md b/docs/CLI.md
index 0570899d..6a2ef20f 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -222,6 +222,8 @@ backends refuse. It is loopback-only; optional `ZEROGRAVITY_API_KEY` protects
 inference. See the [OpenAI-compatible inference guide](OPENAI.md) for the
 actual endpoint matrix, model qualification boundaries and SDK example.
 Public serving compatibility and performance qualification are separate work.
+The existing [ordinary benchmark client](OPENAI.md#ordinary-serving-benchmarks)
+measures Chat, Responses or raw Completions through this same listener.
 
 ### Error diagnostics
 
diff --git a/docs/OPENAI.md b/docs/OPENAI.md
index 0825e768..ce895b1a 100644
--- a/docs/OPENAI.md
+++ b/docs/OPENAI.md
@@ -106,6 +106,65 @@ settings and output are text-only; this is not voice, VAD, session
 resumption or a latency guarantee. See the SDK's `realtime.connect`
 with the same local base URL and a qualified model alias.
 
+### Ordinary serving benchmarks
+
+Benchmark the same public listener rather than a separate execution
+binary. With the already running server above:
+
+~~~sh
+python3 -B tools/serve-bench.py --endpoint http://127.0.0.1:8000 \
+    --model local --request-kind responses --prompt "Say hello." \
+    --requests 4 --concurrency 2 --max-tokens 8 \
+    --provider-snapshot-url http://127.0.0.1:8000/health
+~~~
+
+Run from the repository root. The endpoint is the server origin (without
+/v1). The existing ZEROGRAVITY_API_KEY environment variable is used when
+set; --api-key-env selects another variable. The default request kind
+remains chat. Choose responses for stateless single-assistant text
+SSE, or completions for an explicitly supplied raw
+prompt. Chat and Responses use the selected model's template. The
+benchmark does not render a model-family template for raw Completions.
+
+Use --workload FILE for an open-loop schedule rather than repeated
+closed-loop prompts. For example:
+
+~~~json
+{"schema":"zerogravity.serving.workload.v1","requests":[
+  {"request_id":"a","prompt":"Say hello.","arrival_seconds":0,"tenant":"group-a","max_tokens":8},
+  {"request_id":"b","prompt":"Name a color.","arrival_seconds":0,"tenant":"group-b","max_tokens":8}
+]}
+~~~
+
+The JSON report records the actual request kind, offered/dispatched/
+completed requests, failure classification, output digest, finish reason,
+and actual reported input, output, total and cached-input usage (unknown
+counts remain null). A successful length-limited terminal counts as a
+finished transport request, also reported separately; it is not a complete
+semantic answer. Responses validates sequence, selected model, item and
+response identities, terminal output and usage. Unsupported outputs such as
+reasoning/tool/media items do not masquerade as a supported text sample.
+
+Latency and throughput are end-to-end client observations. TTFT measures
+time to first nonempty text delta (offered time, including open-loop client
+backlog; service TTFT is also retained). SSE chunk intervals are not
+individual token intervals. The optional health snapshots preserve actual
+effective scheduler config, catalog and counters; they are raw provider
+observations, not independent physical proof. In ZeroGravity, scheduler
+attempted/completed count execution steps; use registration
+performance.completed_requests for completed model requests. Workload
+tenant labels are not authenticated server tenants.
+
+The existing --return-token-ids extension is available only for explicitly
+enabled legacy Chat/Completions diagnostics; Responses refuses that option.
+Absent individual token observations do not create token ITL or qualified
+goodput. The paired tools/serve-compare.py accepts the same --request-kind
+for both providers, including warmups, and preserves that kind in its
+report and workload-matrix summaries. It does not imply the other provider
+implements that route or that a measured ratio establishes source/math/
+hardware equivalence. Compare exact output/usage/finish and verify source,
+tokenizer and execution separately. See --help on each tool.
+
 ### Compatibility and diagnostics
 
 The existing listener bounds HTTP/1.1 bodies, headers, connections,
```

### 50f6e276 feat(serving): resolve native cohort and exact ROCm envelope at preparation

```text
50f6e276395850ea66c93b3624e86d08217d96d4
2026-11-27T15:21:36Z
feat(serving): resolve native cohort and exact ROCm envelope at preparation

Share qualified cohort candidates with CUDA smart selection, preserve explicit SDK and legacy paths, add automatic or explicit canonical configuration and exact HIP admission envelope. Require complete terminal input/total usage for matched comparisons. Focused policy and offline comparison checks pass; physical and assembled qualification pending. Preserve pinned provider recovery hold.

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/cpu-gpu-optimization/TODO.md
M	.agents/plans/serving-and-speculation/TODO.md
M	crates/zerogravity-cli/src/control_host/settings.rs
M	crates/zerogravity-cli/src/resident.rs
M	crates/zerogravity-cli/src/run_cli/qwen_source.rs
M	crates/zerogravity-cli/src/serve/canonical.rs
M	crates/zerogravity-cli/src/serve/mod.rs
M	crates/zerogravity-cli/src/tui/settings.rs
M	crates/zerogravity-cli/src/web/settings.rs
M	crates/zerogravity-gpu/src/hip/native/source_budget.rs
M	crates/zerogravity/src/builtins/text/qwen_source.rs
M	crates/zerogravity/src/builtins/text/qwen_source/load.rs
M	crates/zerogravity/src/configuration.rs
M	crates/zerogravity/src/models.rs
M	crates/zerogravity/src/pipelines/document.rs
M	crates/zerogravity/tests/configuration.rs
M	docs/CLI.md
M	docs/OPENAI.md
M	tools/serve-compare.py
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 7dc2c28e..a23c34ce 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,62 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — ordinary serving benchmark / bounded Phase 2 exit (27 Nov)
+### Current checkpoint — P3A public native preparation and baseline recovery (27 Nov)
+
+Fresh review at signed Phase 2 exit 02b4fbb2 confirmed L5 clean,
+previous full gate 2,603/0/112. X2 was 62 commits behind at 450cea55;
+verified incremental bundle SHA256 and fast-forward to exact 02b4fbb2,
+single clean main. No push, new model acquisition, privilege changes,
+pin changes or unrelated work. X2 gfx1151 Ryzen AI MAX+395, 96GiB
+VRAM pool; all three approved original Qwen source manifests present.
+Use actual source verification/admission for payload qualification.
+
+Correct the critical ordinary original-source serving gap, not a second
+runtime. Shared cold Qwen profile candidate widths 8/4/0 reused by
+CUDA smart selection; ordinary HIP resolves requested/automatic
+cohort with the original explicit SDK profile, actual active capacity,
+backend admission and scheduler. Explicit SDK constructors keep their
+semantics. CLI --cohort-width auto|0|4|8 and typed serve.cohort_width
+(auto or omitted) flow through the existing CLI/config/TUI/Web preparation.
+CUDA explicit width uses existing smart overrides, otherwise existing
+auto unchanged. CPU and unqualified routes refuse GPU overrides.
+Optional original ROCm --device-mib auto|MiB / serve.device_mib:
+explicit envelope within live post-headroom availability, no clamping;
+existing HipSourceBudget owns context partition and actual admission.
+Legacy explicit local grammar unchanged. All policy resolves cold.
+Comparator requires complete input/total usage before exact matched
+usage/attested ratio; independent source/state/numerical proof still
+separate. Updated user docs. Focused policy, budget, configuration,
+comparison and owned-lifecycle checks passed on initial assembled
+source; final focused/physical/complete gate pending below.
+
+X2 locked vLLM0.33.0+rocm72 environment is absent: cached venv
+python points to missing pinned Python3.12.14 Nix path. Offline
+realization fails on pinned rust-overlay input and SSL CA path.
+Read-only inventory of L5/A1/X2 found no installed equivalent pinned
+closure. No repin, TLS bypass or new SDK download. Keep restore
+explicitly blocked until approved exact pinned closure can be recovered.
+Native CLR7.2.4/glibc2.44 loader and previous toolchain paths exist.
+Offline Phase2 build first lacked hyper-util sparse index; L5 actual
+locked Linux CLI/SDK graph and local cache provided 22 required
+crate archives (each SHA256 checked against Cargo.lock) plus 37
+missing index entries, copied via verified2.23MB archive to a
+private X2 execution Cargo home target/p3a-cargo-home. Original
+shared cache unchanged; no dependency acquisition. X2 build retry
+and native physical acceptance pending. Logs target/p3a-phase2-build*
+(X2), target/p3a-focused* (L5).
+
+Review follow-through: establish physical current ordinary HIP
+47+3 C1/C8 route with effective width, exact envelope, actual token
+IDs and retirement; then restore pinned optimized vLLM and paired
+original-source 0.8B/2B/27B baseline. Remaining HIP device-greedy
+feedback, native larger regions, ragged/paged/prefix state and
+continuous refill are substantive measured Phase3 work, not
+implemented by configuration changes. Reuse existing CUDA feedback,
+state/cache and physical owners; do not prematurely promote a
+new numerical or state path. No physical parity claim.
+
+### Prior checkpoint — ordinary serving benchmark / bounded Phase 2 exit (27 Nov)
 
 Started at clean signed 3ce1d39b (OA-10). Extended existing
 tools/serve-bench.py, not a new benchmark runtime. One bounded SSE
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index e0534dfa..841262d4 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -905,6 +905,18 @@ Use X2 (gfx1151) as the first measured performance target, then other qualified
 AMD hardware. Source authoring on L5; execution/testing on X2/A1 per the
 handoff. Observe shared capacity and retire only our own allocations.
 
+P3A fresh readiness review: canonical original GPU profile previously
+hard-coded cohort width0 (sequential HIP). Cold automatic/explicit
+cohort and original ROCm exact device-envelope policy now implemented
+through existing config/CLI/control/SDK preparation; comparison
+requires full input/output/total usage. X2 exact Phase2 bundle
+synchronized; missing local Cargo graph restored offline from
+verified L5 cache. Final assembled and actual ordinary physical
+qualification still pending; pinned vLLM closure absent/offline
+restore blocked. Retain source/numerical/ownership rules. Device
+feedback and prefix/paged/ragged/region improvements remain ordered
+measured work, not inferred from configuration.
+
 - [ ] Restore the approved pinned optimized vLLM provider and establish
   fresh matched original-source 0.8B/2B/27B baselines. Use retained V2
   results for engineering direction, not fresh comparisons. Get quick real
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index c00b7b75..20dff4d6 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,7 +18,10 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-Current unit: [Phase 3 ROCm parity](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
+Current unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
+P3A ordinary cold cohort/exact device envelope and comparator usage
+completeness implemented; X2 Phase2 sync and local locked Cargo restore
+complete. Physical/assembled gate and pinned vLLM restore outstanding.
 OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
 cold endpoint markers/help, documented actual supported routes and
 capability limits, and focused-qualified safe error/refusal behavior.
diff --git a/.agents/plans/cpu-gpu-optimization/TODO.md b/.agents/plans/cpu-gpu-optimization/TODO.md
index 7e29b0da..cb7107c2 100644
--- a/.agents/plans/cpu-gpu-optimization/TODO.md
+++ b/.agents/plans/cpu-gpu-optimization/TODO.md
@@ -31,6 +31,30 @@ Architecture: [Astra high shared/family/model boundary review](../pipeline-compo
 
 ## Uncommitted
 
+### P3A — fresh ordinary ROCm readiness review (27 Nov)
+
+- [x] Synchronize exact accepted Phase2 L5 commit to clean X2 via
+  verified incremental bundle (02b4fbb2). Restore missing locked Linux
+  crate inputs from L5 into private execution Cargo home, no network.
+- [x] Ordinary HIP cold automatic/explicit cohort selection through
+  shared existing profile; explicit device envelope within live
+  headroom. Typed CLI/config and original SDK semantics; no extra
+  engine. Strict comparison input/output/total usage completeness.
+  Final focused/assembled and actual physical public verification pending.
+- [ ] Recover exact approved vLLM0.33.0+rocm72 closure. Offline
+  realization blocked on absent pinned rust-overlay and CA path;
+  previous venv interpreter missing, no alternate local closure.
+  No model/SDK acquisition or pin/TLS/host change.
+- [ ] Actual public native 47+3 C1/C8 (0.8B/2B), 27B C1 feasible
+  envelope, original token IDs and joined retirement; then fresh
+  paired optimized vLLM baseline. No historical ratio as acceptance.
+- [ ] Measure and close largest real native costs, including device
+  feedback/greedy, row-wise and attention regions, ragged/stateful
+  cohort work, paged/prefix reuse and sustained refill. Reuse existing
+  shared primitives and original state owners; do not promote by
+  compile-only or narrow timing. No separate GPU engine.
+
+
 ### Expanded owner target — 30 Oct
 
 - [ ] After correctness: optimize CUDA `.8B`/`2B` on l5 and ROCm `.8B`/`2B`/`27B`
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index b3ff0bdf..1d556799 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -301,6 +301,19 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   queues; do not block ordinary supported text serving benchmarks on
   unauthorized acquisition or unimplemented capabilities.
 
+### P3A — canonical original-source serving readiness — 27 Nov
+
+- [x] Cold shared automatic/explicit physical cohort policy, optional
+  exact original ROCm device envelope and existing UI/config surface.
+  Preserve source numerical default and legacy flags; actual source
+  admission and SDK scheduler remain authoritative.
+- [x] Require complete input/output/total usage for comparable matched
+  result, preserve distinct wire/provider clocks and independent
+  numerical/source requirements.
+- [ ] Actual current physical ordinary ROCm route and complete
+  workspace gate; approved pinned vLLM restore remains blocked.
+  Device feedback/state/paged/prefix work belongs to measured Phase3.
+
 ### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
 
 - [x] Extend existing ordinary benchmark, comparator and matrix to
diff --git a/docs/CLI.md b/docs/CLI.md
index 6a2ef20f..9c43a0ea 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -222,6 +222,9 @@ backends refuse. It is loopback-only; optional `ZEROGRAVITY_API_KEY` protects
 inference. See the [OpenAI-compatible inference guide](OPENAI.md) for the
 actual endpoint matrix, model qualification boundaries and SDK example.
 Public serving compatibility and performance qualification are separate work.
+See [original-source GPU serving policy](OPENAI.md#original-source-gpu-serving-policy)
+for automatic physical cohorts, explicit overrides and ROCm memory
+envelopes.
 The existing [ordinary benchmark client](OPENAI.md#ordinary-serving-benchmarks)
 measures Chat, Responses or raw Completions through this same listener.
 
diff --git a/docs/OPENAI.md b/docs/OPENAI.md
index ce895b1a..99ef0612 100644
--- a/docs/OPENAI.md
+++ b/docs/OPENAI.md
@@ -106,6 +106,46 @@ settings and output are text-only; this is not voice, VAD, session
 resumption or a latency guarantee. See the SDK's `realtime.connect`
 with the same local base URL and a qualified model alias.
 
+### Original-source GPU serving policy
+
+Ordinary original-source Qwen routes use the same admitted resident
+preparation as the Rust SDK. For an already verified cached snapshot on
+a supported ROCm device:
+
+~~~sh
+zerogravity serve --offline --model local=qwen3.5-0.8b \
+    --backend rocm --numerical native --active-per-worker 8 \
+    --max-context 1024 --max-output 128
+~~~
+
+The native arithmetic profile is explicit; source arithmetic remains the
+default. Cohort width is automatic when omitted: the current aligned
+native source route selects 8 for active capacity 8, 4 for capacity
+4–7, or sequential otherwise. CUDA retains its existing capacity-aware
+smart preparation. Use --cohort-width auto|0|4|8 to override a profile
+(0 is sequential); unsupported or unfitted plans refuse. The configured
+active-session count and actual cohort widths are separate from client
+concurrency. No change to the original explicit SDK profile semantics.
+
+For a controlled ROCm comparison, optionally add --device-mib 24576
+(24 GiB) and --headroom 0 to request that exact total device envelope
+within actual allocator-reported available memory. An explicit envelope
+does not silently shrink and includes the original context partition.
+--device-mib auto restores live-capacity selection. The current canonical
+explicit device envelope applies to original ROCm source only; existing
+legacy local diagnostic flags retain their original meaning. The typed
+profile keys serve.cohort_width and serve.device_mib accept integers or
+auto (or omit for automatic). The existing health/catalog and scheduler snapshots
+report actual selected capacity and cohort width; an unsupported
+capability or capacity is not silently promoted.
+
+For matched measurements, verify the original source payload and
+tokenizer independently (for example model verify on the selected
+cached snapshot), use the same raw framed prompt/token IDs and actual
+generation controls, and compare measured effective memory envelopes.
+A utilization fraction is not itself a proof of equal capacity.
+A caller-attested throughput ratio is not an independent parity grant.
+
 ### Ordinary serving benchmarks
 
 Benchmark the same public listener rather than a separate execution
```

### b4c52d4c docs(ROCm): record physical public-path readiness and remaining baseline blocker

```text
b4c52d4cc5242fe40f49b610b86ebfe92259a663
2026-11-27T15:31:15Z
docs(ROCm): record physical public-path readiness and remaining baseline blocker

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/cpu-gpu-optimization/TODO.md
M	.agents/plans/serving-and-speculation/TODO.md
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index a23c34ce..c9676e35 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -85,8 +85,13 @@ Legacy explicit local grammar unchanged. All policy resolves cold.
 Comparator requires complete input/total usage before exact matched
 usage/attested ratio; independent source/state/numerical proof still
 separate. Updated user docs. Focused policy, budget, configuration,
-comparison and owned-lifecycle checks passed on initial assembled
-source; final focused/physical/complete gate pending below.
+comparison and owned-lifecycle checks passed; final typed CLI/config
+checks and full isolated assembled gate pass at signed 50f6e276
+(2,603 passed/0 failed/112 ignored, 326 Rust suites, 519s), including
+portable release, TUI/Web, installer and benchmark/comparator checks.
+The initial fixtures exposed CPU-device override and v2's deliberate
+null refusal; final checks use the existing explicit-device contract
+and literal auto, not a schema relaxation.
 
 X2 locked vLLM0.33.0+rocm72 environment is absent: cached venv
 python points to missing pinned Python3.12.14 Nix path. Offline
@@ -100,13 +105,32 @@ locked Linux CLI/SDK graph and local cache provided 22 required
 crate archives (each SHA256 checked against Cargo.lock) plus 37
 missing index entries, copied via verified2.23MB archive to a
 private X2 execution Cargo home target/p3a-cargo-home. Original
-shared cache unchanged; no dependency acquisition. X2 build retry
-and native physical acceptance pending. Logs target/p3a-phase2-build*
-(X2), target/p3a-focused* (L5).
-
-Review follow-through: establish physical current ordinary HIP
-47+3 C1/C8 route with effective width, exact envelope, actual token
-IDs and retirement; then restore pinned optimized vLLM and paired
+shared cache unchanged; no dependency acquisition. Phase2 build retry
+passed. Verified incremental bundle then fast-forwarded X2 to exact
+50f6e276 and the incremental offline release build passed. Both hosts
+clean at execution checkpoint; documentation-only acceptance follows.
+
+Actual public native ROCm on X2, original BF16, HipRocBlasBf16MixedV2,
+1024 context, 47-token raw Completions prompt + 3 output, private
+loopback, one warmup per load, active limit8, real token metrics.
+24GiB envelope on 0.8B/2B, 75GiB on 27B. Automatic width8:
+0.8B C1 23.2614/C8 41.2765 tok/s, 2B C1 10.5900/C8 29.4667,
+27B C1 2.2217. Explicit width0 0.8B C8 23.8878 tok/s.
+Each cell has exact 47/3/50 usage per request and expected IDs
+[248068,198,90700] (0.8B/2B), [248068,198,760] (27B). Both auto
+C8 cells reached native peak8 and published three actual width8
+cohorts; explicit sequential C8 published zero cohorts. All request
+owners retired, SIGTERM joined listener/workers, socket refused after
+exit. Final device VRAM returned to starting 270815232 bytes,
+GPU idle and no KFD process owners. Rates are short offered-window
+canaries, not a fresh vLLM comparison or sustained/long-context claim.
+Logs: X2 target/p3a-phase2-build*, p3a-policy-build.log,
+p3a-public-08-auto.log, p3a-public-rest.log and their per-load JSON;
+L5 target/p3a-focused*, p3a-final-focused-2.log, p3a-assembled.log.
+No additional product benchmark or scratch driver committed.
+
+Review follow-through: native public readiness accepted for these
+cells; restore exact pinned optimized vLLM and establish fresh paired
 original-source 0.8B/2B/27B baseline. Remaining HIP device-greedy
 feedback, native larger regions, ragged/paged/prefix state and
 continuous refill are substantive measured Phase3 work, not
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 841262d4..08d98370 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -911,9 +911,15 @@ cohort and original ROCm exact device-envelope policy now implemented
 through existing config/CLI/control/SDK preparation; comparison
 requires full input/output/total usage. X2 exact Phase2 bundle
 synchronized; missing local Cargo graph restored offline from
-verified L5 cache. Final assembled and actual ordinary physical
-qualification still pending; pinned vLLM closure absent/offline
-restore blocked. Retain source/numerical/ownership rules. Device
+verified L5 cache. Signed 50f6e276 passes full isolated assembled
+gate (2,603/0/112; 326 suites; 519s) and actual public native
+47+3 canaries: 0.8B C1/C8 23.26/41.28, 2B 10.59/29.47,
+27B C1 2.22 tok/s; exact IDs/usage/envelopes, actual width8
+publications on both small C8 cells and explicit sequential0
+control (0.8B C8 23.89 tok/s), joined retirement. See current
+handoff for scope. Pinned vLLM closure absent/offline restore
+blocked, no fresh parity claim. Retain source/numerical/ownership
+rules. Device
 feedback and prefix/paged/ragged/region improvements remain ordered
 measured work, not inferred from configuration.
 
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index 20dff4d6..c8b88d8a 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -20,8 +20,11 @@ work and the recovered OA-7E work. The
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
 Current unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
 P3A ordinary cold cohort/exact device envelope and comparator usage
-completeness implemented; X2 Phase2 sync and local locked Cargo restore
-complete. Physical/assembled gate and pinned vLLM restore outstanding.
+completeness implemented at 50f6e276; X2 exact commit sync and locked
+offline Cargo restore complete. Full gate 2,603/0/112 (326 suites,
+519s) and real 0.8B/2B C1/C8, 27B C1 native public cells pass;
+explicit sequential control passed. Pinned vLLM restore remains
+blocked; next fresh paired baseline and measured native optimization.
 OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
 cold endpoint markers/help, documented actual supported routes and
 capability limits, and focused-qualified safe error/refusal behavior.
diff --git a/.agents/plans/cpu-gpu-optimization/TODO.md b/.agents/plans/cpu-gpu-optimization/TODO.md
index cb7107c2..cad2c1b5 100644
--- a/.agents/plans/cpu-gpu-optimization/TODO.md
+++ b/.agents/plans/cpu-gpu-optimization/TODO.md
@@ -40,14 +40,20 @@ Architecture: [Astra high shared/family/model boundary review](../pipeline-compo
   shared existing profile; explicit device envelope within live
   headroom. Typed CLI/config and original SDK semantics; no extra
   engine. Strict comparison input/output/total usage completeness.
-  Final focused/assembled and actual physical public verification pending.
+  Signed 50f6e276; focused and full isolated assembled gate passed
+  (2,603/0/112, 326 suites, 519s). Exact implementation synchronized
+  to X2 and offline release build passed.
 - [ ] Recover exact approved vLLM0.33.0+rocm72 closure. Offline
   realization blocked on absent pinned rust-overlay and CA path;
   previous venv interpreter missing, no alternate local closure.
   No model/SDK acquisition or pin/TLS/host change.
-- [ ] Actual public native 47+3 C1/C8 (0.8B/2B), 27B C1 feasible
-  envelope, original token IDs and joined retirement; then fresh
-  paired optimized vLLM baseline. No historical ratio as acceptance.
+- [x] Actual public native 47+3 C1/C8 (0.8B/2B), 27B C1; exact
+  24/24/75GiB envelopes, original IDs and full usage, joined
+  retirement. Width8 actual publications at both small C8 cells;
+  width0 explicit control. Rates 23.26/41.28, 10.59/29.47, 2.22
+  tok/s respectively, sequential 0.8B C8 23.89. Scope/logs in handoff.
+- [ ] Fresh paired optimized vLLM baseline after exact pinned restore.
+  No historical ratio as acceptance.
 - [ ] Measure and close largest real native costs, including device
   feedback/greedy, row-wise and attention regions, ragged/stateful
   cohort work, paged/prefix reuse and sustained refill. Reuse existing
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index 1d556799..a6d7ff5e 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -310,8 +310,12 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
 - [x] Require complete input/output/total usage for comparable matched
   result, preserve distinct wire/provider clocks and independent
   numerical/source requirements.
-- [ ] Actual current physical ordinary ROCm route and complete
-  workspace gate; approved pinned vLLM restore remains blocked.
+- [x] Actual current physical ordinary ROCm route and complete
+  workspace gate at 50f6e276: 2,603/0/112, 326 suites, 519s.
+  All tested 0.8B/2B C1/C8 and 27B C1 native cells exact IDs/usage,
+  actual cohort and envelope, explicit sequential control and
+  joined retirement. See handoff for measurement scope.
+- [ ] Approved pinned vLLM restore and paired baseline remain blocked.
   Device feedback/state/paged/prefix work belongs to measured Phase3.
 
 ### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
```

### 56e0aed3 docs(ROCm): accept restored pinned vLLM provider on X2

```text
56e0aed3c2ed30d036657fa1089f56f5c81aead5
2026-11-27T16:35:50Z
docs(ROCm): accept restored pinned vLLM provider on X2

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/cpu-gpu-optimization/TODO.md
M	.agents/plans/serving-and-speculation/TODO.md
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 57c3492a..60e9ce04 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,37 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 28 Nov — pinned X2 optimized vLLM restored and qualified
+
+X2 exact original Nix provider vLLM0.33.0+rocm72 restored with unchanged
+lockfiles and actual GC root target/p3a-vllm-rocm. Distribution
+Torch2.13.0+git733fca1/Triton3.8.0+git669b31ac, HIP7.2.53211/gfx1151.
+Real BF16 GPU GEMM passed. Authenticated cached original snapshots:
+all manifest file lengths and SHA256 digests independently checked.
+Private network, ordinary vLLM HTTP Completions, BF16 text-only,
+1024 context, max-num-seqs8, prefix caching disabled, generation-config
+vllm, raw47+3 greedy prompt; default optimized compile/capture (no
+enforce-eager). One warm-up and two timed waves per cell.
+
+| Original model | Configured envelope | C1 output tok/s | C8 output tok/s | C1/C8 TTFT p95 median (ms) |
+| --- | ---: | ---: | ---: | ---: |
+| Qwen3.5-0.8B | 24GiB | 53.58705 | 214.7124 | 37.67 / 76.84 |
+| Qwen3.5-2B | 24GiB | 36.32835 | 141.5806 | 42.24 / 107.92 |
+| Qwen3.8-27B | 75GiB | 3.79715 | 13.48045 | 301.24 / 1230.11 |
+
+81/81 requests expected IDs [248068,198,90700] (small) or
+[248068,198,760] (27B), exact input/output/total 47/3/50,
+243 generated tokens. Three real owned provider starts and exits0;
+model loading memory 1.5/4.05/51.53GiB, vLLM KV budget
+20.89/18.18/19.53GiB; before and after each 270815232 B VRAM,
+0% busy/no KFD owner. X2 target/p3a-vllm-serving-validation/
+per-wave JSON and server logs; runtime/import/build records in handoff.
+These standalone medians supersede the missing-provider status and
+give current optimization direction. They are not a fresh paired
+ZeroGravity comparison: next use the existing owned comparator,
+verify effective capacity and original-source equivalence, then
+measure the dominant native costs. No new production source change.
+
 ## 27 Nov — ordinary serving benchmark (functional CPU acceptance)
 
 Public tools/serve-bench.py over the ordinary canonical CPU listener
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index c9676e35..ef1e3e44 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -93,12 +93,36 @@ The initial fixtures exposed CPU-device override and v2's deliberate
 null refusal; final checks use the existing explicit-device contract
 and literal auto, not a schema relaxation.
 
-X2 locked vLLM0.33.0+rocm72 environment is absent: cached venv
-python points to missing pinned Python3.12.14 Nix path. Offline
-realization fails on pinned rust-overlay input and SSL CA path.
-Read-only inventory of L5/A1/X2 found no installed equivalent pinned
-closure. No repin, TLS bypass or new SDK download. Keep restore
-explicitly blocked until approved exact pinned closure can be recovered.
+X2 locked vLLM0.33.0+rocm72 provider restored and validated (28 Nov).
+Previously the pinned Python/venv, flake input and default CA path
+were missing. User authorized online acquisition. Existing trusted
+Nix CA bundle enabled fetching the unchanged locked inputs; the initial
+online build stopped with 359/369 derivations available. Eight large
+remaining ROCm7.2.3 binary-cache archives (2,423,034,224 bytes) were
+recovered via bounded resumable HTTPS ranges and all compressed SHA256
+hashes matched original signed cache metadata (85s). Bulk copy failed
+on dependency order; exact-path dependency-ordered Nix copy with normal
+signature validation registered all eight. Final locked offline build
+passed (70s). X2 target/p3a-vllm-rocm is an actual Nix GC root for
+/nix/store/fj4ixqrcw77mqi2wqqjkw1f1gxd6dkba-zerogravity-vllm-rocm.
+Use ZG_VLLM_CACHE_HOME=$PWD/target/p3a-vllm-validation-cache for the
+successfully prepared private Python/JIT environment. Old user cache
+untouched. No model downloads, repinning or TLS/signature bypass.
+Logs target/p3a-vllm-{cache-resume,cache-import-ordered,nix-finish,runtime-check,serving-validation}.log
+and target/p3a-vllm-serving-validation/{08,2b,27b}/.
+Actual distribution vLLM0.33.0+rocm72/Torch2.13.0+git733fca1/
+Triton3.8.0+git669b31ac; HIP7.2.53211, gfx1151, BF16 GEMM passed.
+All three original payload manifests independently verified; normal
+optimized text-only serving with torch.compile and graph capture,
+prefix caching disabled, BF16, context1024, max-num-seqs8, raw47+3
+Completions, configured envelopes24/24/75GiB. Each C1/C8 cell one
+warmup/two timed waves, 81/81 requests exact expected IDs and 47/3/50
+usage per request, 243 output tokens. Fresh standalone median tok/s:
+0.8B 53.58705/214.7124, 2B 36.32835/141.5806, 27B 3.79715/13.48045.
+Each owned provider SIGTERM exit0, socket retired, actual device
+returned to 270815232 bytes VRAM, 0% busy, no KFD owner. Private
+isolated loopback. All validation passed in 463s. These are new
+provider qualification cells, not paired comparison/parity evidence.
 Native CLR7.2.4/glibc2.44 loader and previous toolchain paths exist.
 Offline Phase2 build first lacked hyper-util sparse index; L5 actual
 locked Linux CLI/SDK graph and local cache provided 22 required
@@ -130,8 +154,9 @@ L5 target/p3a-focused*, p3a-final-focused-2.log, p3a-assembled.log.
 No additional product benchmark or scratch driver committed.
 
 Review follow-through: native public readiness accepted for these
-cells; restore exact pinned optimized vLLM and establish fresh paired
-original-source 0.8B/2B/27B baseline. Remaining HIP device-greedy
+cells; exact pinned optimized vLLM restored and qualified. Establish
+fresh paired original-source 0.8B/2B/27B baseline with the existing
+owned lifecycle/comparator and matching effective settings. Remaining HIP device-greedy
 feedback, native larger regions, ragged/paged/prefix state and
 continuous refill are substantive measured Phase3 work, not
 implemented by configuration changes. Reuse existing CUDA feedback,
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 08d98370..29cf8a19 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -917,16 +917,21 @@ gate (2,603/0/112; 326 suites; 519s) and actual public native
 27B C1 2.22 tok/s; exact IDs/usage/envelopes, actual width8
 publications on both small C8 cells and explicit sequential0
 control (0.8B C8 23.89 tok/s), joined retirement. See current
-handoff for scope. Pinned vLLM closure absent/offline restore
-blocked, no fresh parity claim. Retain source/numerical/ownership
+handoff for scope. Pinned vLLM0.33.0+rocm72 restored on X2,
+GC-rooted and real optimized BF16 public 47+3 C1/C8 qualified for all
+three original models, 81/81 exact IDs/usage and joined retirement.
+Fresh standalone medians 53.59/214.71, 36.33/141.58, 3.80/13.48
+tok/s; no fresh paired parity claim. Retain source/numerical/ownership
 rules. Device
 feedback and prefix/paged/ragged/region improvements remain ordered
 measured work, not inferred from configuration.
 
-- [ ] Restore the approved pinned optimized vLLM provider and establish
-  fresh matched original-source 0.8B/2B/27B baselines. Use retained V2
-  results for engineering direction, not fresh comparisons. Get quick real
-  C1/C8 feedback; extend the declared campaign after working results.
+- [x] Restore the approved pinned optimized vLLM provider and qualify
+  actual original-source 0.8B/2B/27B C1/C8 serving on X2.
+- [ ] Establish fresh paired original-source 0.8B/2B/27B baselines
+  through the existing owned comparator. Use retained V2 results and
+  fresh standalone vLLM cells for engineering direction, not paired
+  comparisons. Get quick real C1/C8 feedback; extend the campaign.
 - [ ] Native row-wise and attention regions: eliminate unnecessary intermediate
   materialization and exact-reference scalar passes within explicitly
   qualified native arithmetic. Compose complete normalization/residual,
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index c8b88d8a..804d930d 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -23,8 +23,10 @@ P3A ordinary cold cohort/exact device envelope and comparator usage
 completeness implemented at 50f6e276; X2 exact commit sync and locked
 offline Cargo restore complete. Full gate 2,603/0/112 (326 suites,
 519s) and real 0.8B/2B C1/C8, 27B C1 native public cells pass;
-explicit sequential control passed. Pinned vLLM restore remains
-blocked; next fresh paired baseline and measured native optimization.
+explicit sequential control passed. Pinned vLLM restored and rooted;
+all three original models C1/C8 optimized HTTP, 81/81 exact requests
+and physical retirement pass. Next fresh paired baseline and measured
+native optimization.
 OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
 cold endpoint markers/help, documented actual supported routes and
 capability limits, and focused-qualified safe error/refusal behavior.
diff --git a/.agents/plans/cpu-gpu-optimization/TODO.md b/.agents/plans/cpu-gpu-optimization/TODO.md
index cad2c1b5..bc7abb72 100644
--- a/.agents/plans/cpu-gpu-optimization/TODO.md
+++ b/.agents/plans/cpu-gpu-optimization/TODO.md
@@ -43,10 +43,12 @@ Architecture: [Astra high shared/family/model boundary review](../pipeline-compo
   Signed 50f6e276; focused and full isolated assembled gate passed
   (2,603/0/112, 326 suites, 519s). Exact implementation synchronized
   to X2 and offline release build passed.
-- [ ] Recover exact approved vLLM0.33.0+rocm72 closure. Offline
-  realization blocked on absent pinned rust-overlay and CA path;
-  previous venv interpreter missing, no alternate local closure.
-  No model/SDK acquisition or pin/TLS/host change.
+- [x] Recover exact approved vLLM0.33.0+rocm72 closure, user-authorized
+  acquisition with unchanged pins; verified signed Nix cache restore,
+  final locked offline build and GC root. Actual gfx1151 BF16 GEMM,
+  optimized public original 0.8B/2B/27B C1/C8, 81/81 exact IDs/usage
+  and joined retirement. No model download or TLS/signature bypass.
+  Handoff/baseline record scope and logs.
 - [x] Actual public native 47+3 C1/C8 (0.8B/2B), 27B C1; exact
   24/24/75GiB envelopes, original IDs and full usage, joined
   retirement. Width8 actual publications at both small C8 cells;
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index a6d7ff5e..55ab8f46 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -315,8 +315,10 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   All tested 0.8B/2B C1/C8 and 27B C1 native cells exact IDs/usage,
   actual cohort and envelope, explicit sequential control and
   joined retirement. See handoff for measurement scope.
-- [ ] Approved pinned vLLM restore and paired baseline remain blocked.
-  Device feedback/state/paged/prefix work belongs to measured Phase3.
+- [x] Approved pinned vLLM restore and actual optimized original-source
+  HTTP C1/C8 on X2, all three models 81/81 exact IDs/usage and retired.
+- [ ] Fresh paired optimized baseline through existing owned comparator;
+  device feedback/state/paged/prefix work belongs to measured Phase3.
 
 ### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
 
```

### f79dce28 feat(hip): keep native greedy feedback in the resident source flight

```text
f79dce288abdd1c41bf788f54d8947317f02acc6
2026-11-28T00:05:19Z
feat(hip): keep native greedy feedback in the resident source flight

M	crates/zerogravity-gpu/src/resident_batch_greedy.rs
M	crates/zerogravity-gpu/src/resident_inference.rs
M	crates/zerogravity-gpu/src/resident_inference/resident_text.rs
M	crates/zerogravity-gpu/src/resident_inference/resident_text/cohort.rs
M	crates/zerogravity-gpu/src/resident_inference/resident_text/hip_cohort.rs
M	crates/zerogravity-gpu/src/resident_program/bf16_projection.rs
M	crates/zerogravity-gpu/src/resident_program/forward_source.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs
M	crates/zerogravity/src/builtins/text/qwen_source/execute.rs
M	crates/zerogravity/src/builtins/text/qwen_source/load.rs
```


### c0440c15 fix(bench): honor configured graceful provider shutdown interval

```text
c0440c1502f9aaf1a4821770942f63f64acaf639
2026-11-28T00:13:57Z
fix(bench): honor configured graceful provider shutdown interval

M	tools/serve-lifecycle.py
```


### 4f148fed style(hip): keep greedy width selection lint-clean

```text
4f148feda12c5e53b7b7ad8f5c9eeb5e68224bb2
2026-11-28T00:15:36Z
style(hip): keep greedy width selection lint-clean

M	crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs
```


### 5990d9aa docs(ROCm): record compact feedback qualification and first paired baseline

```text
5990d9aa92e9015da75f2cee7fa512644ee84f38
2026-11-28T00:19:05Z
docs(ROCm): record compact feedback qualification and first paired baseline

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/cpu-gpu-optimization/TODO.md
M	.agents/plans/serving-and-speculation/TODO.md
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 60e9ce04..9d52509a 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,51 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 28 Nov — native V2 compact feedback candidate f79dce28
+
+X2 actual original BF16, exact configured 24/24/75GiB envelopes,
+active8/cohort auto, context1024, raw47+3 greedy Completions.
+Physical compact/full-readout differential passed (0.8B singleton
+prefill and aligned decode, exact token/value bits, 12-byte packet,
+foreign/stale root rejection). Public canary cells: one warm-up,
+one timed request wave at each C1/C8. Standalone, not paired medians.
+
+| Original model | C1 output tok/s | C8 output tok/s | C1/C8 TTFT p95 (ms) |
+| --- | ---: | ---: | ---: |
+| Qwen3.5-0.8B | 23.2965 | 42.5450 | 72.55 / 417.11 |
+| Qwen3.5-2B | 10.5066 | 30.4600 | 134.46 / 538.17 |
+| Qwen3.8-27B | 2.2104 | 5.2262 | 677.30 / 3515.85 |
+
+27 measured requests / 81 output tokens plus warmups (three models,
+C1+C8 each), exact expected IDs and complete usage, actual width8
+publications and 12 native sampler dispatches per C8 cell. No
+failure/pending/active owners; joined provider shutdown, device
+retired. Complete native feedback path removes the vocabulary
+readback (993280 to 12 bytes per selected token); no large speedup
+in this short workload. Optimize dominant native compute/dispatch
+next, not a new host orchestration loop. Logs X2 p3b-public.log,
+p3b-physical-differential.log and per-cell JSON directories.
+
+### Fresh owned paired 0.8B optimized baseline
+
+X2 native f79dce28, lifecycle c0440c15, restored pinned vLLM, exact
+original manifest files and tokenizer authenticated. Eight fresh owned
+provider processes (ABBA per concurrency), 64 measured requests,
+47+3 raw greedy Completions, context1024, configured 24GiB each.
+
+| Concurrency | Native median output tok/s | vLLM median output tok/s | Native/vLLM |
+| --- | ---: | ---: | ---: |
+| 1 | 24.1796 | 65.21545 | 37.076% |
+| 8 | 42.62495 | 226.56605 | 18.813% |
+
+Exact response-bound IDs, text hash, input/output/total usage and
+finish; complete requests and accepted shutdowns, GPU returned to
+idle. Throughput only, not SLO goodput or independent numeric/state
+equivalence. Actual admission and provider policies are not asserted
+identical beyond declared workload and configured envelope.
+X2 target/p3b-paired-08/comparison.json; first rejected lifecycle
+attempt retained. 2B/27B fresh paired campaigns and full gate pending.
+
 ## 28 Nov — pinned X2 optimized vLLM restored and qualified
 
 X2 exact original Nix provider vLLM0.33.0+rocm72 restored with unchanged
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index ef1e3e44..82565520 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,68 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — P3A public native preparation and baseline recovery (27 Nov)
+### Current checkpoint — P3B native HIP compact token feedback (28 Nov)
+
+Signed native source f79dce28, exact bundle transfer to X2 (clean main).
+L5 source only; preserve unrelated unstaged Cargo.toml debug profile.
+Native V2 (HipRocBlasBf16MixedV2) now performs greedy selection within
+the original resident flight for singleton and aligned 2/4/8 cohorts.
+One shared cold reduction arena (admitted and compiled), original
+private 12-byte token/status packet, checked BF16-widened finite
+values and numeric first-tie semantics, original root/receipt
+publication. The next embedding gathers directly from the verified
+resident BF16 matrix using the committed device packet, checking
+actual token ID against the bound invocation. No host vocabulary
+readback or separate token-ID buffer upload in the steady greedy
+loop (the bound invocation ID remains a validation scalar). Existing full-logit reference/diagnostic paths retained.
+HIP decode frontier compatibility stays aligned; independent of
+compact readout. Existing CUDA sampler and root ownership reused.
+Native sampler stages reported through existing fused_sampler counter.
+
+HIP CLI/SDK compilation passed. X2 actual original 0.8B differential
+(native_hip_compact_feedback_matches_full_readout, 22.04s) passes:
+singleton and two-row aligned cohort compact IDs/value bits equal
+full-logit oracle, 12-byte readbacks, foreign/stale committed packets
+refused, original root publication and retirement. All original
+0.8B/2B/27B public 47+3 C1/C8 canaries pass at configured envelopes
+24/24/75GiB; actual width8 cohorts and twelve sampler stages each
+C8 wave, exact IDs and 47/3/50 usage, no active/failed owners after
+settle. Standalone rates 23.2965/42.5450, 10.5066/30.4600,
+2.2104/5.2262 output tok/s. Prior 27B C8 absent. Physical device
+returns to idle allocation after the joined processes exit.
+X2 target/p3b-physical-differential.log, p3b-public.log and
+p3b-public-{08,2b,27b}/. Do not treat these narrow canaries as
+paired performance or sustained-generation parity.
+
+Owned comparator exposed a real lifecycle issue: prior hardcoded
+300ms foreground SIGTERM grace escalated vLLM shutdown to SIGKILL
+despite the configured 60s interval. First paired sample correctly
+rejected, original processes and GPU allocation retired. Signed
+c0440c15 uses the specified bounded foreground grace, keeps short
+auxiliary-command cleanup and the original strict exit/evidence
+criteria. Delayed-SIGTERM and full source-free lifecycle/comparator
+self-tests pass (20s). First assembled gate stopped on a new strict
+Clippy then/then_some lint after feature compilation; signed
+4f148fed applies the behavior-identical fix. Retry passed the preceding
+HIP/Vulkan/CUDA/default feature checks and strict lint, but was stopped
+during subsequent test-dependency compilation at the turn boundary.
+Full assembled gate remains outstanding (target/p3b-assembled-retry.log);
+do not claim full workspace acceptance.
+Fresh 0.8B paired optimized campaign completed (X2 c0440c15, native
+executable f79dce28, 8 fresh owned provider lifecycles, 64 timed requests,
+47+3, context1024, configured 24GiB, ABBA per C1/C8, manifest files
+authenticated). Exact response-bound output IDs/text, usage and finish,
+all successful and clean shutdown. C1 native/vLLM 24.1796/65.21545
+tok/s (37.076%); C8 42.62495/226.56605 (18.813%). No independent
+numerical/state equivalence or SLO goodput claim. Idle VRAM restored
+274452480 bytes, GPU busy0. Logs X2 target/p3b-paired-retry.log and
+p3b-paired-08/comparison.json; 2B/27B paired campaigns remain open.
+Remaining: measured native rowwise/attention closed regions, reducing
+host dispatch and repeated private temporal work, paged/hybrid KV,
+prefix/COW sharing and ragged refill/regroup. Reuse existing source,
+state, resource, and compiled-region primitives. No separate engine.
+
+### Prior checkpoint — P3A public native preparation and baseline recovery (27 Nov)
 
 Fresh review at signed Phase 2 exit 02b4fbb2 confirmed L5 clean,
 previous full gate 2,603/0/112. X2 was 62 commits behind at 450cea55;
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 29cf8a19..9a63d064 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -922,9 +922,15 @@ GC-rooted and real optimized BF16 public 47+3 C1/C8 qualified for all
 three original models, 81/81 exact IDs/usage and joined retirement.
 Fresh standalone medians 53.59/214.71, 36.33/141.58, 3.80/13.48
 tok/s; no fresh paired parity claim. Retain source/numerical/ownership
-rules. Device
-feedback and prefix/paged/ragged/region improvements remain ordered
-measured work, not inferred from configuration.
+rules. P3B compact HIP V2 greedy feedback at f79dce28 physically
+validated: original singleton/cohort exact full-logit differential,
+compact packet/committed-device embedding and three original model
+C1/C8 public canaries. Existing source/reference profiles preserved.
+Fresh owned 0.8B C1/C8 paired native/vLLM medians 24.18/65.22 and
+42.62/226.57 tok/s, all exact response IDs/text/usage/finish, joined
+retirement. Configured envelope matched; no independent state or SLO
+parity claim. 2B/27B paired and complete assembled gate remain open.
+Prefix/paged/ragged/region improvements remain ordered measured work.
 
 - [x] Restore the approved pinned optimized vLLM provider and qualify
   actual original-source 0.8B/2B/27B C1/C8 serving on X2.
diff --git a/.agents/plans/cpu-gpu-optimization/TODO.md b/.agents/plans/cpu-gpu-optimization/TODO.md
index bc7abb72..5dd88a71 100644
--- a/.agents/plans/cpu-gpu-optimization/TODO.md
+++ b/.agents/plans/cpu-gpu-optimization/TODO.md
@@ -54,10 +54,18 @@ Architecture: [Astra high shared/family/model boundary review](../pipeline-compo
   retirement. Width8 actual publications at both small C8 cells;
   width0 explicit control. Rates 23.26/41.28, 10.59/29.47, 2.22
   tok/s respectively, sequential 0.8B C8 23.89. Scope/logs in handoff.
-- [ ] Fresh paired optimized vLLM baseline after exact pinned restore.
-  No historical ratio as acceptance.
-- [ ] Measure and close largest real native costs, including device
-  feedback/greedy, row-wise and attention regions, ragged/stateful
+- [x] Fresh paired optimized 0.8B C1/C8 baseline after pinned restore:
+  24.1796/65.21545 and 42.62495/226.56605 native/vLLM tok/s;
+  exact response IDs/text/usage/finish, accepted owned retirement.
+- [ ] Fresh paired 2B/27B and complete assembled gate (retry stopped
+  during test-dependency compilation). No historical ratio as acceptance.
+- [x] HIP native V2 compact device greedy feedback (f79dce28):
+  shared BF16 reduction and committed packet, resident embedding gather;
+  cold prepared arena, original root/flight, reference profile preserved.
+  Actual original 0.8B differential and 0.8B/2B/27B C1/C8 public
+  canaries passed, with real sampler stages and retirement.
+- [ ] Measure and close largest real native costs, including row-wise
+  and attention regions, ragged/stateful
   cohort work, paged/prefix reuse and sustained refill. Reuse existing
   shared primitives and original state owners; do not promote by
   compile-only or narrow timing. No separate GPU engine.
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index 55ab8f46..b670bced 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -317,8 +317,13 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   joined retirement. See handoff for measurement scope.
 - [x] Approved pinned vLLM restore and actual optimized original-source
   HTTP C1/C8 on X2, all three models 81/81 exact IDs/usage and retired.
-- [ ] Fresh paired optimized baseline through existing owned comparator;
-  device feedback/state/paged/prefix work belongs to measured Phase3.
+- [x] Native HIP V2 compact device feedback (f79dce28): actual original
+  singleton/cohort differential and all three C1/C8 public canaries
+  passed. Existing width/alignment, resource and receipt owners retained.
+- [x] Fresh paired 0.8B C1/C8 optimized baseline through existing owned
+  comparator; c0440c15 honors configured foreground shutdown grace.
+- [ ] Fresh paired 2B/27B and full assembled gate completion;
+  temporal/state/paged/prefix work belongs to measured Phase3.
 
 ### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
 
```

### 54b2c910 perf(hip): compose source-exact RMS rows and flattened recurrent gates

```text
54b2c910f468acc63a8298e330ce194812e30e43
2026-11-28T00:26:34Z
perf(hip): compose source-exact RMS rows and flattened recurrent gates

M	crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/math.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs
M	crates/zerogravity-gpu/src/source_activation.rs
M	crates/zerogravity-gpu/src/source_rms.rs
M	crates/zerogravity-gpu/src/source_rms/kernels.rs
M	crates/zerogravity-gpu/src/source_rms/prepared.rs
A	crates/zerogravity-gpu/src/source_rms/region.rs
```


### 72de2442 docs(ROCm): qualify native row regions and refresh paired baseline

```text
72de2442df59f414adb51c49bb3e9330e035b769
2026-11-28T00:48:35Z
docs(ROCm): qualify native row regions and refresh paired baseline

M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/FULL_IMPLEMENTATION_PLAN.md
M	.agents/plans/README.md
M	.agents/plans/cpu-gpu-optimization/TODO.md
M	.agents/plans/serving-and-speculation/TODO.md
```

```diff
diff --git a/.agents/docs/CURRENT_BASELINE.md b/.agents/docs/CURRENT_BASELINE.md
index 9d52509a..144e431e 100644
--- a/.agents/docs/CURRENT_BASELINE.md
+++ b/.agents/docs/CURRENT_BASELINE.md
@@ -5,6 +5,69 @@ It replaces older benchmark/evidence chronology as engineering authority. Git
 history preserves prior experiments; do not carry old benchmark artifacts or
 historical comparison numbers into new implementation decisions.
 
+## 28 Nov — source-exact native row regions (54b2c910)
+
+X2 original 0.8B/2B, configured 24GiB, active8/cohort auto,
+context1024/max-output16, raw47+3/16 greedy HTTP Completions.
+Separate retained pre-region f79dce28 and current 54b2c910 processes,
+one warmup and three timed waves per cell, exact source token
+sequences and usage. The row region's physical operator differential
+matches every output/residual bit and rejects invalid input.
+
+| Model | Output tokens | Concurrency | Prior tok/s | Region tok/s | Change |
+| --- | ---: | ---: | ---: | ---: | ---: |
+| 0.8B | 3 | 1 | 23.3372 | 26.2245 | +12.37% |
+| 0.8B | 3 | 8 | 43.2131 | 51.8365 | +19.96% |
+| 0.8B | 16 | 1 | 33.7680 | 36.1097 | +6.93% |
+| 0.8B | 16 | 8 | 87.0618 | 95.5494 | +9.75% |
+| 2B | 3 | 1 | 10.5284 | 11.0995 | +5.42% |
+| 2B | 3 | 8 | 30.7837 | 35.3980 | +14.99% |
+| 2B | 16 | 1 | 12.9543 | 13.1619 | +1.60% |
+| 2B | 16 | 8 | 53.6712 | 56.9583 | +6.12% |
+
+Actual dispatches for each model: 47+3 C1 9883->5542, C8
+55923->27369; 47+16 C1 31086->19790, C8 116802->71465.
+216 measured requests / 2052 generated tokens across four owned
+processes, plus warmups. Exact old/new IDs, all usage, joined shutdown
+and VRAM274452480 after each. This is a native A/B, not a new
+paired vLLM comparison. Retain prior paired baseline separately.
+Logs X2 target/p3c-ab.log and p3c-{base,new}-{08,2b}/summary.json.
+Output16 median wave p95 TTFT / client-delivery ITL (ms):
+0.8B C1 72.61->60.76 / 27.45->26.33, C8 410.51->323.00 /
+71.41->69.01; 2B C1 134.38->122.00 / 74.30->73.85, C8
+528.17->432.73 / 124.64->121.56. Larger prefill benefit than
+cached decode; next re-localize actual recurrent/projection costs.
+
+### Fresh pre-region paired 2B optimized baseline
+
+Same pinned vLLM and f79dce28 native, authenticated original source,
+configured 24GiB, raw47+3, context1024, eight fresh ABBA provider
+processes (four per concurrency), 64 timed requests, exact response
+IDs/text/usage/finish and accepted shutdown/idle GPU.
+
+| Concurrency | Native median tok/s | vLLM median tok/s | Native/vLLM |
+| --- | ---: | ---: | ---: |
+| 1 | 10.53485 | 40.1755 | 26.222% |
+| 8 | 30.67695 | 144.6099 | 21.214% |
+
+X2 target/p3b-paired-2b/comparison.json. Throughput, not independent
+numerical/state equivalence or SLO goodput.
+
+### Fresh post-region paired 27B C8 optimized baseline
+
+Current native 54b2c910 vs pinned vLLM, original verified BF16
+snapshot/tokenizer, configured 75GiB, context1024, active8, raw47+3.
+Fresh ABBA, four owned providers, 32 timed requests, identical
+response-bound IDs, output text, usage and finish, all accepted
+shutdowns. Actual native 5.8759/5.8545 and vLLM 13.5432/13.4853
+output tok/s; median 5.8652/13.51425 (43.4%). Median wave p95
+TTFT 3015.83/1223.20ms. Native/pinned source attestation matched,
+not independent numerical/state equivalence or SLO goodput.
+X2 target/p3c-paired-27b-c8/comparison.json; idle VRAM274452480,
+GPU busy0, no KFD owner. This qualifies the new region on 27B,
+not a controlled 27B before/after optimization measurement.
+Fresh paired 27B C1 remains open.
+
 ## 28 Nov — native V2 compact feedback candidate f79dce28
 
 X2 actual original BF16, exact configured 24/24/75GiB envelopes,
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 82565520..14becacf 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,80 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — P3B native HIP compact token feedback (28 Nov)
+### Current checkpoint — P3C native row regions (28 Nov)
+
+Signed source 54b2c910 on L5, exact incremental bundle to X2.
+Keep unrelated unstaged Cargo.toml on L5. Native V2 now lowers complete
+direct/residual RMS rows into one original cascade/inverse kernel plus
+the retained normalization/gamma/store tail. Guarded normal FP32
+add/product with the existing exact fallback; same source reduction
+order, BF16 casts, gamma and finite-status semantics. No changed
+numerical profile or new runtime; reuse original resident scratch,
+cold catalogue, flight and validation. The prior exact staged
+reference path and dormant scalar/tail primitives remain available.
+GDN's post-normalization gate uses one actual flattened token-row
+launch, sharing the original per-element activation helper.
+
+Physical HIP operator differential (region_matches_staged_rms_on_hip)
+passes in 7.19s: exact output and residual bits for source widths
+128/256/1024/2048/5120, up to 129 independent groups, signed zeros,
+tiny/subnormal values, gamma modes and invalid-input status.
+X2 offline release build passed (37s); focused GPU test compiled and
+ran. L5 HIP CLI/SDK compile and strict default production Clippy pass.
+The first standalone GPU test check timed out compiling dependencies;
+the actual release test build and differential resolved that attempt.
+
+Public native A/B: retained pre-region executable f79dce28 vs current
+54b2c910, same 24GiB configured envelope, active8/cohort auto,
+context1024, max-output16, raw47-token prompt. Warm-up then three
+timed waves per C1/C8 and 3/16 output tokens. All 216 measured
+requests / 2052 generated tokens exact old/new sequences and usage,
+actual cohort/publication counters, all four owned servers retired.
+See CURRENT_BASELINE for median rates and dispatches. No large
+decode-wide parity claim. Short C8 improves 0.8B 43.21->51.84 (+20%),
+2B 30.78->35.40 (+15%), dispatches 55,923->27,369. Longer C8 0.8B
+87.06->95.55, 2B 53.67->56.96. Keep the measured native region.
+X2 target/p3c-physical-region.log, p3c-ab.log and p3c-{base,new}-{08,2b}/.
+
+Fresh 2B owned paired baseline before region optimization completed:
+f79dce28 native, pinned vLLM, authenticated original source/tokenizer,
+eight fresh processes ABBA per C1/C8, 64 requests exact response IDs,
+text, usage/finish and accepted shutdown. C1 10.53485/40.1755,
+C8 30.67695/144.6099 native/vLLM tok/s. Idle VRAM274452480.
+X2 target/p3c-paired-2b.log and p3b-paired-2b/comparison.json.
+Fresh 27B C8 owned ABBA at current 54b2c910 (not a native A/B):
+same authenticated original snapshot/tokenizer, pinned vLLM,
+configured 75GiB, active8/cohort auto, context1024, raw47+3.
+Four fresh providers, 32 measured requests, exact response-bound
+IDs/text/usage/finish, all accepted shutdowns and joined retirement.
+Native samples 5.8759/5.8545, vLLM 13.5432/13.4853 output tok/s;
+medians 5.8652/13.51425 (43.4%). Median wave p95 TTFT
+3015.83/1223.20ms. Caller-supplied source attestation matched;
+no independent numerical/state equivalence or SLO-goodput claim.
+X2 target/p3c-paired-27b-c8/comparison.json, 563.6s owned campaign,
+idle VRAM274452480, GPU busy0 and no KFD process. Fresh 27B C1
+paired cell remains open; prioritize C8 to qualify the new region
+on the large geometry within this checkpoint.
+Assembled gate (target/p3c-assembled.log) ran to its 1200s
+command timeout. Formatting, architecture, HIP/Vulkan/CUDA feature
+boundaries, strict production/CPU Clippy, CPU workspace tests,
+minimal feature variants, local cache transactions, source-only
+reference/report tests and HTTP-free cache/shared CPU preparation
+completed. 237 completed Rust suites, 1785 passed/0 failed/97
+ignored. Cargo rebuilds and a build-directory lock wait consumed
+the window; stopped during the serving-only rebuild, not a reported
+test failure. Full assembled gate remains outstanding; do not repeat
+physical or completed benchmark work to clear it.
+
+Next measured focus: native temporal/recurrent GDN and attention
+regions; first re-localize remaining actual prefill/decode costs
+on X2 after the row-region change. Keep private state ownership,
+source quality and numerical contracts. Do not retry the rejected
+scalar-only fusion selectors or conclude parity from dispatch counts.
+Consider reusable exact BF16-domain nonlinear evaluation and
+device-native multi-row products where measured costs justify them.
+
+### Prior checkpoint — P3B native HIP compact token feedback (28 Nov)
 
 Signed native source f79dce28, exact bundle transfer to X2 (clean main).
 L5 source only; preserve unrelated unstaged Cargo.toml debug profile.
diff --git a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
index 9a63d064..470ec79f 100644
--- a/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
+++ b/.agents/plans/FULL_IMPLEMENTATION_PLAN.md
@@ -929,8 +929,19 @@ C1/C8 public canaries. Existing source/reference profiles preserved.
 Fresh owned 0.8B C1/C8 paired native/vLLM medians 24.18/65.22 and
 42.62/226.57 tok/s, all exact response IDs/text/usage/finish, joined
 retirement. Configured envelope matched; no independent state or SLO
-parity claim. 2B/27B paired and complete assembled gate remain open.
-Prefix/paged/ragged/region improvements remain ordered measured work.
+parity claim. Fresh pre-region 2B pair: native/vLLM 10.53/40.18 C1,
+30.68/144.61 C8, exact response identity and retirement.
+P3C native row regions 54b2c910: exact RMS differential and native
+A/B for 0.8B/2B C1/C8, 47+3/16, all exact output IDs/usage and
+retirement; short C8 +20%/+15%, long C8 +9.75%/+6.12%.
+Fresh paired 27B C8 at 54b2c910: 5.8652/13.51425 tok/s, 32
+exact timed requests and all four provider retirements. Fresh
+27B paired C1 and complete assembled gate remain open.
+P3C broad gate 1785/0/97 (237 suites), strict production/CPU
+Clippy passed; 1200s timeout in serving-only rebuild after
+cache and CPU preparation checks, no reported test failures.
+Prefix/paged/ragged/remaining temporal/attention regions remain ordered
+measured work.
 
 - [x] Restore the approved pinned optimized vLLM provider and qualify
   actual original-source 0.8B/2B/27B C1/C8 serving on X2.
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index 804d930d..41d5d0f3 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -25,8 +25,14 @@ offline Cargo restore complete. Full gate 2,603/0/112 (326 suites,
 519s) and real 0.8B/2B C1/C8, 27B C1 native public cells pass;
 explicit sequential control passed. Pinned vLLM restored and rooted;
 all three original models C1/C8 optimized HTTP, 81/81 exact requests
-and physical retirement pass. Next fresh paired baseline and measured
-native optimization.
+and physical retirement pass. P3B compact feedback and P3C exact RMS
+row regions/flattened GDN gate physically validated. Fresh paired
+0.8B/2B C1/C8 before region optimization; native A/B 47+3/16 gains
+up to 20%. Fresh 27B C8 pair at 54b2c910, 5.8652/13.51425 tok/s,
+32 exact timed requests and joined retirement. 27B C1 pair and
+assembled gate pending (P3C 1785/0/97 in 237 suites, 1200s
+timeout during serving-only rebuild); next measured
+temporal/recurrent and attention regions.
 OA-9A bounded native text Realtime accepted at 4735621b. OA-10 corrected
 cold endpoint markers/help, documented actual supported routes and
 capability limits, and focused-qualified safe error/refusal behavior.
diff --git a/.agents/plans/cpu-gpu-optimization/TODO.md b/.agents/plans/cpu-gpu-optimization/TODO.md
index 5dd88a71..5f0b414a 100644
--- a/.agents/plans/cpu-gpu-optimization/TODO.md
+++ b/.agents/plans/cpu-gpu-optimization/TODO.md
@@ -57,14 +57,29 @@ Architecture: [Astra high shared/family/model boundary review](../pipeline-compo
 - [x] Fresh paired optimized 0.8B C1/C8 baseline after pinned restore:
   24.1796/65.21545 and 42.62495/226.56605 native/vLLM tok/s;
   exact response IDs/text/usage/finish, accepted owned retirement.
-- [ ] Fresh paired 2B/27B and complete assembled gate (retry stopped
-  during test-dependency compilation). No historical ratio as acceptance.
+- [x] Fresh paired 2B C1/C8 at pre-region f79dce28: native/vLLM
+  10.53485/40.1755 and 30.67695/144.6099, exact response IDs/text/
+  usage/finish and accepted owned retirement.
+- [x] Fresh paired 27B C8 at 54b2c910, same 75GiB configured
+  envelope, 5.8652/13.51425 native/vLLM tok/s, 32 exact timed
+  requests and four joined provider retirements.
+- [ ] Fresh paired 27B C1. No historical ratio as acceptance.
+- [ ] Complete assembled gate remainder. P3C gate 1785/0/97 across
+  237 completed suites, 1200s timeout during serving-only rebuild;
+  strict production lint and physical region qualification passed.
+  Resume remaining checks; no repeated physical A/B required.
 - [x] HIP native V2 compact device greedy feedback (f79dce28):
   shared BF16 reduction and committed packet, resident embedding gather;
   cold prepared arena, original root/flight, reference profile preserved.
   Actual original 0.8B differential and 0.8B/2B/27B C1/C8 public
   canaries passed, with real sampler stages and retirement.
-- [ ] Measure and close largest real native costs, including row-wise
+- [x] Native V2 direct/residual RMS source-exact row region and flattened
+  GDN post-normalization gate (54b2c910). Shared guarded arithmetic,
+  retained staged reference, existing scratch/physical flight. Exact
+  physical operator differential and 0.8B/2B C1/C8 47+3/16 native A/B
+  pass, 216 measured requests, 4 retired processes. Short C8 +20%/+15%,
+  long C8 +9.75%/+6.12%. Do not infer vLLM parity.
+- [ ] Measure and close remaining native costs, including temporal/GDN
   and attention regions, ragged/stateful
   cohort work, paged/prefix reuse and sustained refill. Reuse existing
   shared primitives and original state owners; do not promote by
diff --git a/.agents/plans/serving-and-speculation/TODO.md b/.agents/plans/serving-and-speculation/TODO.md
index b670bced..5705eaab 100644
--- a/.agents/plans/serving-and-speculation/TODO.md
+++ b/.agents/plans/serving-and-speculation/TODO.md
@@ -322,7 +322,14 @@ Contracts: [joint serving/goodput](../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZAT
   passed. Existing width/alignment, resource and receipt owners retained.
 - [x] Fresh paired 0.8B C1/C8 optimized baseline through existing owned
   comparator; c0440c15 honors configured foreground shutdown grace.
-- [ ] Fresh paired 2B/27B and full assembled gate completion;
+- [x] Fresh paired 2B C1/C8 optimized baseline before row-region change:
+  all 64 measured requests exact, 8 owned provider retirements.
+- [x] Native V2 row-region A/B via ordinary public serving on both small
+  models, C1/C8 and output3/16, actual counters and exact output IDs.
+- [x] Fresh paired 27B C8 at 54b2c910: 5.8652/13.51425 native/vLLM
+  tok/s, 32 exact timed requests, 4 accepted provider retirements.
+- [ ] Fresh paired 27B C1 and full assembled gate completion
+  (P3C timeout at serving-only rebuild, 1785/0/97, 237 suites);
   temporal/state/paged/prefix work belongs to measured Phase3.
 
 ### Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov
```

### f2d96eeb feat(ux): focus search explicitly and expose observed model task progress

```text
f2d96eeb76c35d62fe792068ba802dea8ecb0793
2026-11-28T01:23:06Z
feat(ux): focus search explicitly and expose observed model task progress

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/README.md
M	.agents/plans/cli-device-routing/TODO.md
M	.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
M	crates/zerogravity-artifacts/src/cache/mod.rs
M	crates/zerogravity-artifacts/src/cache/store.rs
M	crates/zerogravity-artifacts/tests/cache_transactions.rs
M	crates/zerogravity-cli/src/control_host.rs
M	crates/zerogravity-cli/src/control_host/actions.rs
M	crates/zerogravity-cli/src/control_host/execution.rs
A	crates/zerogravity-cli/src/control_host/progress.rs
M	crates/zerogravity-cli/src/control_host/work.rs
M	crates/zerogravity-cli/src/pull_native.rs
M	crates/zerogravity-cli/src/resident.rs
M	crates/zerogravity-cli/src/tui.rs
M	crates/zerogravity-cli/src/tui/controls.rs
M	crates/zerogravity-cli/src/tui/format.rs
M	crates/zerogravity-cli/src/tui/library.rs
A	crates/zerogravity-cli/src/tui/model_tasks.rs
M	crates/zerogravity-cli/src/tui/view.rs
M	crates/zerogravity-cli/src/web/wire.rs
M	crates/zerogravity-cli/tests/fixtures/tui_shell.py
M	crates/zerogravity/src/control/cache.rs
M	docs/CLI.md
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 14becacf..7adddf8f 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,45 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — P3C native row regions (28 Nov)
+### Current checkpoint — UX-11A/B explicit search and model tasks (28 Nov)
+
+User interrupts P3C to improve native UX before further optimization.
+Only source-authoring L5. Existing unrelated Cargo.toml debug profile
+preserved. Root README unchanged. A/B changes in CLI control_host
+progress/action/worker, native view/library/model_tasks, original
+artifact cache verification and ControlPlane. Wide rail brand/profile,
+no separate title bar/Navigation text; narrow compact Nav retained.
+s/Ctrl-F/click focuses local search; Esc/Enter/Tab leaves filter intact,
+Ctrl-U clears, bare 1–9 switches views outside search, Alt+s Loads
+for Serve. Progress observation is separate from stable action scopes.
+Exact snapshot/known catalog/registration mapping, related pulls
+explicitly related; original download observation, actual hashed bytes
+vs authenticated files, monotonic bounded sampling. Actual loaded
+device from runtime, requested/selected backend as cold observation,
+no fabricated percentage. One most recent matching terminal result
+retained locally (not historical log); native error text bounded,
+never exposed by browser wire. No changed model eligibility. The 30.71
+MiB Gemma snapshot 4cd7a8f5 has no weights role; full Gemma snapshot
+ba32b769 is distinct. Old action log ring lacked actual errors and
+is process-local; earlier GPU failures not recovered. L5 observed
+SM86 RTX3060 laptop 6GiB, AMD DRM 4GiB; debug executable inspected
+before this build lacked GPU features, not proof of user's failing binary.
+
+Focused CLI binary and cache transaction tests 85 passed/0 failed/
+3 ignored; strict Clippy combined frontend/CPU/cache/acquisition/serve,
+TUI-only and Web-only passed; debug CLI built. Actual private-loopback
+PTY shell+settings, appearance, mouse, controls, editor and compact
+ergonomics pass (updated explicit focus and geometry assertions).
+Logs target/ux11ab-final-check.log, ux11ab-pty-{shell,appearance,mouse,ergonomics}.log,
+ux11ab-pty-editor-retry.log and ux11ab-pty-controls-final.log.
+No physical GPU loading qualification or full assembled gate rerun.
+Next **UX-11C** typed causal chain through original error owners and
+timestamped stage/progress/error logs, with native/private vs public
+projection; reproduce exact L5 failures, then D action/refusal
+guidance. See owning UX follow-up design and CLI-device TODO.
+P3C performance resume remains below.
+
+### Prior checkpoint — P3C native row regions (28 Nov)
 
 Signed source 54b2c910 on L5, exact incremental bundle to X2.
 Keep unrelated unstaged Cargo.toml on L5. Native V2 now lowers complete
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index 41d5d0f3..89cb6ffb 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,7 +18,8 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-Current unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
+User-priority [UX-11 A/B presentation follow-up](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) landed; next UX-11C typed error chains and operational logs, then D source-aware action guidance. Pause measured ROCm work at P3C; do not reopen accepted operator evidence.
+Prior unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
 P3A ordinary cold cohort/exact device envelope and comparator usage
 completeness implemented at 50f6e276; X2 exact commit sync and locked
 offline Cargo restore complete. Full gate 2,603/0/112 (326 suites,
diff --git a/.agents/plans/cli-device-routing/TODO.md b/.agents/plans/cli-device-routing/TODO.md
index f318a656..a9e77304 100644
--- a/.agents/plans/cli-device-routing/TODO.md
+++ b/.agents/plans/cli-device-routing/TODO.md
@@ -539,6 +539,24 @@ performance comparison or new HIP/Vulkan placement qualification.
 
 ## Uncommitted
 
+### UX-11 — user-priority native presentation and diagnostics (28 Nov)
+
+Design: [TUI polish follow-up](../cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).
+- [x] A: explicit search focus, bare numeric views, retained filters,
+  compact brand/profile rail, narrow Nav; mouse/actions and tiny
+  terminal preserved.
+- [x] B: exact-source task observations in selected Models pane,
+  original verification bytes/files, shared download counters,
+  requested/resolved backend, runtime registration/device, last
+  observed native result; distinguish missing weight role.
+  Safe Web action wire carries stage/counters, not native error text.
+- [ ] C next: proper typed causal error chains and local/public
+  diagnostic boundaries, timestamped correlated stage/progress/error
+  logs, actual L5 reproduction. Review bounded local retention.
+- [ ] D: source-aware runnable/refusal guidance and action consistency
+  using original planner; no verification prerequisite or fallback
+  inferred from inventory. Return to measured P3D after UX checkpoint.
+
 ### Other deferred work
 
 - [ ] Optional deeper exact per-request/phase and individual layer
diff --git a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
index 03adaa85..39a446b6 100644
--- a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
+++ b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
@@ -25,17 +25,56 @@ existing resolver validates all fit and compatibility; cold inventory is not
 an execution guarantee. Real CPU lifecycle and complete assembled gate passed;
 see the owner TODO and current handoff for evidence.
 
+## 28 Nov — UX-11 follow-up (user priority before ROCm continuation)
+
+**A/B design:** existing foreground action slot carries one observational
+stage, subject, requested/resolved backend and latest matching terminal
+outcome; no new task owner, scheduler, or persisted history. Progress
+is separate from stable action authorization scope. Cache reader
+reports actual bounded hash bytes and authenticated file counts on
+its original descriptor/cancel boundary, sampled at 100ms or file
+completion. Reuse original DownloadSummary in Models and Downloads.
+Exact snapshot/catalog/registration identity; related repository
+pulls labelled as related. Actual device is published only by the
+loaded runtime registration. Missing weight role is a metadata-only
+observation; no blanket "verify first" admission gate. Native retained
+error text is bounded and not serialized by browser projection.
+Unknown totals/stages remain unknown.
+
+**C (next):** audit typed failure propagation end to end (cold
+selection/configuration, admission, source/loader, original runtime
+and control/serve). Preserve original causal chain, typed codes,
+stage, requested/available resources and requested/resolved execution
+through boundaries; do not flatten and reconstruct from strings.
+Log actual timestamp, action/source correlation, elapsed stage,
+coalesced real progress, terminal reason. Trusted local details retain
+actionable cause; public HTTP/browser default remains safe bounded
+projection, explicit detailed error policy remains authoritative.
+Review bounded local log persistence/recovery rather than claiming
+process-local ring can recover past sessions. Reproduce L5 actual
+Auto/CUDA/ROCm failures using the appropriate full-feature build,
+exact selected sources/device, original owners; do not change runtime
+qualification to make an action look successful.
+
+**D:** exact source/route eligibility and actionable refusal/preflight
+from the existing planner, consistent menu/keyboard/Web enforcement.
+Metadata-only snapshots lack weight payloads; present actual missing
+role/refusal and supported acquisition/inspection actions. A complete
+unverified snapshot can be loadable because load authenticates its own
+reader; verification is not execution admission. Preserve real memory
+and backend eligibility, no silent downgrade or automatic acquisition.
+
 ## 1. Intent
 
 **26 Nov user-directed minimalism — toolbar-free, object-first.**
 Full accessibility is not exhaustive visibility. The left rail owns
-visible destinations; the header owns brand and active profile. No
-permanent action toolbar at any width. Searchable views have one inline
-search field at the top; ordinary printable characters (including
-former shortcuts and digits) focus and filter the current local list
-immediately. Ctrl-F focuses search, Ctrl-U clears, Esc clears active
-search, mouse caret/selection and bounded paste use the existing editor.
-Arrow keys select/scroll, Tab leaves search without discarding it.
+visible destinations. **28 Nov UX-11A supersedes the old header and
+type-to-filter contract:** wide rail owns brand and active profile,
+without a Navigation title or separate global title bar. Narrow
+workspace retains its compact Nav control. No permanent action toolbar.
+Searchable views have one inline field; s/Ctrl-F or mouse focuses it,
+typing/paste only edit when focused, Ctrl-U clears, Esc/Enter/Tab return
+to the list and preserve its filter. Arrow keys select/scroll.
 Filters stay with each view/shelf; no query triggers acquisition or
 execution. No second inventory, remote search or draft store.
 
@@ -55,10 +94,11 @@ unnecessary new cards or persistent header controls. Exact identity,
 full revisions, provenance, raw byte counts and diagnostic receipts
 remain available on demand through Details.
 
-Keyboard conflict resolved deliberately: in searchable views every
-ordinary printable character is search text, not a command. Alt+1–9
-switches views, Alt+letter explicitly invokes existing operation
-shortcuts, F4/F10 open context/session, Ctrl-Q quits outside modal;
+Keyboard conflict resolved deliberately: only focused search consumes
+ordinary printable characters. Bare 1–9 switches views outside search;
+Alt+1–9 remains available during search, Alt+letter invokes operation
+shortcuts (Models Load for Serve is Alt+s), F4/F10 open context/session,
+Ctrl-Q quits outside modal;
 F1/Alt+? help, Alt+: destination palette. Non-search views retain
 their ordinary shortcuts. Existing typed request/confirmation owners
 and press/release exact-scope revalidation remain authoritative.
diff --git a/docs/CLI.md b/docs/CLI.md
index 9c43a0ea..47ec3bcd 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -142,15 +142,23 @@ retains direct YAML value editing. The relevant pane has one action menu
 when the selected row is not visible or a list is absent. The footer
 Menu (F10) holds Web, Appearance, Refresh and Quit.
 
-Type to focus inline search and filter the current local shelf or list
-immediately. Ctrl-F focuses search, Ctrl-U clears, Esc clears active
-search, Tab leaves the field. Arrow keys select/scroll results. In
-searchable views ordinary letters, digits and punctuation are input,
-not actions. Alt+1–9 switches views; Alt+letter invokes the indicated
-operation shortcut. F1/Alt+? shows help, Alt+: opens the destination
-palette, Ctrl-Q quits outside dialogs. Non-search views retain bare
-operation shortcuts. Models show aligned human-readable sizes
-(B/KiB/MiB/GiB and larger units). Details in the context menu (Alt-D)
+In searchable views, press s or Ctrl-F, or click the inline field to
+focus search. Only focused search consumes typing and paste. Ctrl-U
+clears; Esc, Enter or Tab returns to list focus while retaining the
+filter. Arrow keys select/scroll results. Bare 1–9 switches views
+outside search; Alt+1–9 also works from search. Alt+letter invokes
+the indicated operation shortcut (Models Load for Serve is Alt+s).
+F1/Alt+? shows help, Alt+: opens the destination palette, Ctrl-Q
+quits outside dialogs. The wide rail contains the product and active
+profile; narrow terminals retain their compact navigation control.
+Models show human-readable sizes (B/KiB/MiB/GiB and larger units),
+distinguish snapshots without weights, and show exact-source task
+stages, elapsed time, observed verification/download counters and
+the most recent matching action outcome. Related repository pulls
+are not exact snapshot operations. Verification reports bytes hashed
+and files authenticated separately; inventory/verification does not
+grant execution. Actual loaded backend/device comes from the runtime
+registration. No fabricated load percentage or persistent task history. Details in the context menu (Alt-D)
 opens exact metadata, full digest/revision, raw bytes and last action
 result without executing inspection or verification. Disabled actions
 cannot activate; changed observations require choosing again.
```

### 6986470e docs(ux): require durable mode-aware operational logging

```text
6986470e46c1cc5d0ac4601dc9163cf041d73e7b
2026-11-28T01:25:22Z
docs(ux): require durable mode-aware operational logging

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/cli-device-routing/TODO.md
M	.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 7adddf8f..784ea54e 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -93,8 +93,17 @@ ux11ab-pty-editor-retry.log and ux11ab-pty-controls-final.log.
 No physical GPU loading qualification or full assembled gate rerun.
 Next **UX-11C** typed causal chain through original error owners and
 timestamped stage/progress/error logs, with native/private vs public
-projection; reproduce exact L5 failures, then D action/refusal
-guidance. See owning UX follow-up design and CLI-device TODO.
+projection. User explicitly requires live durable logging: original
+host ring is in-memory only (128 entries); one-off reporter already
+uses stderr, NixOS unit already routes both streams to journal, no
+shared durable host event sink exists. Interactive host defaults to
+private XDG session log; one-off diagnostics stay stderr; foreground/
+service emits continuous journal-friendly stderr, explicit file override,
+bounded retention, no duplicate mandatory service file. One shared
+event contract with actual stage, typed errors and safe public
+projection; independent of clients. Detailed contract in UX follow-up
+design, not implemented yet. Reproduce exact L5 failures, then D
+action/refusal guidance. See owning UX follow-up design and CLI-device TODO.
 P3C performance resume remains below.
 
 ### Prior checkpoint — P3C native row regions (28 Nov)
diff --git a/.agents/plans/cli-device-routing/TODO.md b/.agents/plans/cli-device-routing/TODO.md
index a9e77304..222420a3 100644
--- a/.agents/plans/cli-device-routing/TODO.md
+++ b/.agents/plans/cli-device-routing/TODO.md
@@ -552,7 +552,12 @@ Design: [TUI polish follow-up](../cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).
   Safe Web action wire carries stage/counters, not native error text.
 - [ ] C next: proper typed causal error chains and local/public
   diagnostic boundaries, timestamped correlated stage/progress/error
-  logs, actual L5 reproduction. Review bounded local retention.
+  logs, actual L5 reproduction. Required durable mode-aware logging:
+  one-off stderr/stdout separation, private XDG live session files
+  for interactive hosts with bounded retention, foreground/service
+  stderr suitable for journald; explicit destination override.
+  One shared event contract, no dependence on the currently open UI,
+  no credentials/output contents, no implicit service enablement.
 - [ ] D: source-aware runnable/refusal guidance and action consistency
   using original planner; no verification prerequisite or fallback
   inferred from inventory. Return to measured P3D after UX checkpoint.
diff --git a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
index 39a446b6..ee472745 100644
--- a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
+++ b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
@@ -50,8 +50,54 @@ Log actual timestamp, action/source correlation, elapsed stage,
 coalesced real progress, terminal reason. Trusted local details retain
 actionable cause; public HTTP/browser default remains safe bounded
 projection, explicit detailed error policy remains authoritative.
-Review bounded local log persistence/recovery rather than claiming
-process-local ring can recover past sessions. Reproduce L5 actual
+**Durable logging is required (28 Nov user clarification).** One
+shared structured operational event contract and host-owned sink
+selection; the 128-entry live ring is only a presentation projection.
+Capture at the owning action/runtime/serving boundary, independent
+of whether a TUI/Web client is present, with monotonic sequence,
+UTC wall-clock timestamp, elapsed duration, process/session and
+action/registration/request correlation, stage and typed failure
+chain. Coalesce progress, not terminal outcomes. No per-token or
+per-layer logs by default; never log prompts, generated text, secrets,
+credentials or arbitrary request bodies. Preserve typed resource
+details and useful sanitized causal diagnostics.
+
+Default destination follows actual process mode:
+- One-off CLI: diagnostics on stderr, primary output on stdout; no
+  implicit file creation or persistent history. Keep JSON/JSONL
+  command output machine-readable.
+- Interactive TUI / embedded Web control host: private live session
+  log under `$XDG_STATE_HOME/abird/zerogravity/logs/` (fallback
+  `$HOME/.local/state/abird/zerogravity/logs/`). A unique file per
+  session/process avoids concurrent writers. Expose current log path
+  in native diagnostics and support bounded recent-session inspection.
+  Do not print ordinary diagnostic lines into the alternate screen.
+- Foreground serving or managed service: continuous timestamped,
+  non-ANSI, line-oriented stderr, even without a client or TTY.
+  The NixOS service already specifies StandardOutput/StandardError
+  journal; journalctl owns service collection and retention. No
+  mandatory duplicate file or unreliable systemd environment
+  detection. Explicit file/format/level override for users who want
+  a separate live file, including foreground serving.
+
+Use existing output policy and shared error/event types; avoid
+parallel logging APIs or runtime-owned filesystem policy. A private
+file sink with bounded retention/rotation, predictable permissions,
+complete records, final flush/join and visible sink-failure state;
+preserve other sessions and never delete arbitrary files. Retention
+limits and exact flags belong to the implementation contract. Logging
+must not silently drop errors or block inference hot paths; optional
+verbose diagnostics remain bounded and appropriately redacted. Public
+browser/API remains a safe projection, not a raw-file endpoint.
+Review the stale NixOS service bootstrap description and real serving
+wiring as part of service logging qualification, without silently
+enabling a service or changing deployment/restart policy. Verify
+one-off stdout purity/no state side effects, actual interactive live
+file and session recovery, concurrent sessions, service stderr without
+TTY, and sink failure/shutdown. Old sessions without a durable sink
+cannot be recovered retroactively.
+
+Reproduce L5 actual
 Auto/CUDA/ROCm failures using the appropriate full-feature build,
 exact selected sources/device, original owners; do not change runtime
 qualification to make an action look successful.
```

### d2a96f45 feat(ux): persist operational logs and preserve typed action failures

```text
d2a96f457a266fd54d7bf474dfb089859871493c
2026-11-28T02:08:01Z
feat(ux): persist operational logs and preserve typed action failures

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/README.md
M	.agents/plans/cli-device-routing/TODO.md
M	.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
M	crates/zerogravity-cli/src/commands.rs
M	crates/zerogravity-cli/src/control_host.rs
M	crates/zerogravity-cli/src/control_host/actions.rs
D	crates/zerogravity-cli/src/control_host/logs.rs
M	crates/zerogravity-cli/src/control_host/progress.rs
M	crates/zerogravity-cli/src/control_host/work.rs
M	crates/zerogravity-cli/src/main.rs
M	crates/zerogravity-cli/src/output.rs
A	crates/zerogravity-cli/src/output/operational.rs
A	crates/zerogravity-cli/src/output/operational/ring.rs
M	crates/zerogravity-cli/src/output/presentation.rs
M	crates/zerogravity-cli/src/resident.rs
M	crates/zerogravity-cli/src/serve/canonical.rs
M	crates/zerogravity-cli/src/serve/mod.rs
M	crates/zerogravity-cli/src/serve/shutdown.rs
M	crates/zerogravity-cli/src/tui.rs
M	crates/zerogravity-cli/src/tui/logs.rs
M	crates/zerogravity-cli/src/tui/view.rs
M	crates/zerogravity-cli/src/web.rs
M	crates/zerogravity-cli/src/web/http.rs
A	crates/zerogravity-cli/tests/fixtures/operational_logs.py
M	crates/zerogravity-cli/tests/fixtures/web_shell.py
M	crates/zerogravity-cli/tests/run_unified.rs
M	crates/zerogravity-cli/web/dist/app.js
M	crates/zerogravity-cli/web/dist/style.css
M	crates/zerogravity-cli/web/src/settings.jsx
M	crates/zerogravity-cli/web/src/styles.css
M	crates/zerogravity-engine/src/router/dispatch.rs
M	crates/zerogravity-engine/src/router/error.rs
M	crates/zerogravity-engine/src/router/pending.rs
M	crates/zerogravity/src/builtins/text/qwen_source/execute.rs
M	crates/zerogravity/src/control/events.rs
M	docs/CLI.md
M	nix/module.nix
M	scripts/check.sh
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index 784ea54e..cb2c35e9 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,88 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — UX-11A/B explicit search and model tasks (28 Nov)
+### Current checkpoint — UX-11C operational logging and L5 reproduction (28 Nov)
+
+Source-authoring only L5, one persistent main checkout. Preserve unrelated
+Cargo.toml debug profile and root README. User requested live logs,
+actual error causes and L5 failure diagnosis before more optimization.
+C extends original control/runtime owners, not a second action system.
+A/B and accepted P3C evidence below remain valid. New `output/operational`
+process sink and shared bounded ring: command stderr (no implicit file),
+private XDG interactive/standalone Web JSONL session, foreground serve
+plain timestamped stderr suitable for existing systemd journal. Explicit
+`ZEROGRAVITY_LOG_FILE`, `_FORMAT`, `_LEVEL`; four 4 MiB segments/session,
+retain 16 closed sessions on startup, preserve live sessions via locks,
+private permissions, visible sink failure, flush/live and sync/retire.
+Explicit file retention operator-owned. No deployment. Native Logs shows
+current path, UTC time, stage, elapsed and bounded local causes; Web only
+safe fields, rebuilt assets. Prior sessions inspected via files/journal,
+not historical in-app browser. Transient runtime stream reports gaps;
+not lossless audit, no per-token logging or private response contents.
+Generation/download/settings failures can suppress raw causes to avoid
+sensitive input. Local third-party diagnostics bounded/sanitized, not
+universal secret recognition. Preserve original `ServiceError` through
+action worker, core and external origins, resource byte fields, parser
+and spawn causes; safe public projection retained. Route observation
+before cold capacity checks, actual loaded placement from registration.
+Serve consumes owner events without UI; joined retirement retained.
+NixOS module stale description corrected, existing policy unchanged.
+
+Actual full-feature L5 debug CLI reproduction, original cached model
+sources and isolated config/state, 1024 context, 3 output, one worker and
+active request. Plain Gemma metadata-only 4cd7a8f5 missing required roles;
+full ba32b769 ambiguous roles in current GGUF-oriented route (not proof
+of corrupt original Safetensors). Plain CUDA had no bound eligible CUDA
+device, Auto selected HIP then unavailable, explicit HIP unavailable.
+With existing Nix glibc2.44 loader, CUDA13.5/CCCL/NVRTC/cuBLAS and ROCm7.2.4/
+rocBLAS, HIP PCI 0000:05:00.0 real fixed-workspace/native/root admission
+503 `resource_exhausted`, exact required 9,885,299,712 bytes vs available
+8,870,966,887 bytes (84.393s). Do not equate HIP available pool with DRM
+VRAM alone. Configured CUDA PCI 0000:01:00.0 RTX3060 SM86 loaded original
+Qwen0.8B d7c7bf56 and actual 11 input +3 output tokens, length finish;
+164.650s cold debug run (not performance evidence), original unload and
+clean process/device retirement. No model downloads/weight changes.
+Old failing process environment not recovered: these are comparable
+current reproductions. Run-local existing-store-path workaround
+`bash target/ux11c-l5-launch.sh --offline` passes device list; not a
+stable packaged fix or installed service. Launcher retains the validated
+full binary in its run-local configured directory independently of
+feature-specific Cargo output; rechecked CUDA physical binding.
+Logs `target/ux11c-l5-repro.log`
+and run-local XDG state. No user shell/profile/install changes.
+
+Focused validation: final 69 CLI unit passed/0 failed/3 ignored; engine
+error tests 4/0 and control event test 1/0. Strict Clippy default full
+feature, TUI/Web/serve/no-default and combined frontend/CPU/cache/
+acquisition/serve; default CLI build passed; npm tests/build assets,
+Nix parse and Rust fmt/diff checks passed. Early compile/lint errors
+corrected, not claimed passing attempts. Real process fixture one-off
+JSON purity/no state, private file/mode/threshold, fallback, actual CPU
+listener HTTP failure on live stderr, safe Web log projection, control
+settings lifecycle and joined retirement passed. Native PTY shell and
+settings pass. Original cache verification 1,769,917,190 bytes, 11/11
+files, 40 samples while running, exact monotonic terminal totals in
+39.585s. Final logs `target/ux11c-close-gate.log`,
+`target/ux11c-acceptance.log`, `target/ux11c-full-build-retry.log`,
+`target/ux11c-process-tests.log`, `target/ux11c-close-process.log`.
+Process regression fixture is wired into assembled checks and its exact
+CPU+serve integration invocation passed 1/0 (`target/ux11c-regression.log`).
+Architecture checker and its self-test passed. Additional broader GPU
+feature gate stopped at checkpoint boundary during HIP compilation;
+full assembled gate remains open. No new physical parity claim.
+
+Next UX-11D: source/route-aware eligibility and precise actionable
+refusal across menu/keyboard/Web and planner. Distinguish absent weights
+from valid unsupported original family, compiled backend from real
+SDK/device binding and memory admission. Durable Nix/default launch
+runtime environment using existing pinned dependencies, no hard-coded
+host paths in product, no implicit downloads or deployment. Actual HIP
+capacity constraint must not be relaxed to hide error. No mandatory
+verification before original authenticating load. Retain current typed
+failure boundaries, audit remaining lossy upstream conversions where
+needed. Finish assembled gate; then return to measured P3D.
+
+### Prior checkpoint — UX-11A/B explicit search and model tasks (28 Nov)
 
 User interrupts P3C to improve native UX before further optimization.
 Only source-authoring L5. Existing unrelated Cargo.toml debug profile
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index 89cb6ffb..decffa03 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,7 +18,7 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-User-priority [UX-11 A/B presentation follow-up](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) landed; next UX-11C typed error chains and operational logs, then D source-aware action guidance. Pause measured ROCm work at P3C; do not reopen accepted operator evidence.
+User-priority [UX-11 A/B/C presentation and operational diagnostics](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) landed; next D source-aware action guidance and durable runtime launch environment. L5 configured CUDA original 0.8B generation passed; actual HIP capacity refusal remains. Focused C gates passed; full assembled gate outstanding. Pause measured ROCm work at P3C; do not reopen accepted operator evidence.
 Prior unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
 P3A ordinary cold cohort/exact device envelope and comparator usage
 completeness implemented at 50f6e276; X2 exact commit sync and locked
diff --git a/.agents/plans/cli-device-routing/TODO.md b/.agents/plans/cli-device-routing/TODO.md
index 222420a3..45051e2b 100644
--- a/.agents/plans/cli-device-routing/TODO.md
+++ b/.agents/plans/cli-device-routing/TODO.md
@@ -550,17 +550,21 @@ Design: [TUI polish follow-up](../cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).
   requested/resolved backend, runtime registration/device, last
   observed native result; distinguish missing weight role.
   Safe Web action wire carries stage/counters, not native error text.
-- [ ] C next: proper typed causal error chains and local/public
-  diagnostic boundaries, timestamped correlated stage/progress/error
-  logs, actual L5 reproduction. Required durable mode-aware logging:
-  one-off stderr/stdout separation, private XDG live session files
-  for interactive hosts with bounded retention, foreground/service
-  stderr suitable for journald; explicit destination override.
-  One shared event contract, no dependence on the currently open UI,
-  no credentials/output contents, no implicit service enablement.
-- [ ] D: source-aware runnable/refusal guidance and action consistency
-  using original planner; no verification prerequisite or fallback
-  inferred from inventory. Return to measured P3D after UX checkpoint.
+- [x] C: typed action failure propagation and local/public boundaries;
+  timestamped mode-aware operational sink, real verification progress,
+  bounded private retention, foreground stderr/journal, explicit
+  file/format/level. Actual L5 source/runtime/capacity reproduction,
+  configured CUDA original 0.8B real generation and retirement passed.
+  Focused process, Rust, strict feature-specific Clippy and Web gates
+  passed; assembled process regression wired and passed.
+  Full assembled gate remains open. See current handoff for exact scope.
+- [ ] D next: source-aware runnable/refusal guidance and action
+  consistency using original planner; distinguish absent payloads from
+  unsupported original family, compiled backend from usable runtime,
+  actual capacity refusal from missing SDK. Durable Nix/default launch
+  environment, not run-local store-path launcher; no implicit acquisition,
+  deployment, verification prerequisite or inventory-derived fallback.
+  Close assembled gate and return to measured P3D.
 
 ### Other deferred work
 
diff --git a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
index ee472745..9d9e8370 100644
--- a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
+++ b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
@@ -41,7 +41,7 @@ observation; no blanket "verify first" admission gate. Native retained
 error text is bounded and not serialized by browser projection.
 Unknown totals/stages remain unknown.
 
-**C (next):** audit typed failure propagation end to end (cold
+**C (implemented; focused qualification passed):** audit typed failure propagation end to end (cold
 selection/configuration, admission, source/loader, original runtime
 and control/serve). Preserve original causal chain, typed codes,
 stage, requested/available resources and requested/resolved execution
@@ -102,13 +102,59 @@ Auto/CUDA/ROCm failures using the appropriate full-feature build,
 exact selected sources/device, original owners; do not change runtime
 qualification to make an action look successful.
 
-**D:** exact source/route eligibility and actionable refusal/preflight
+**C outcome (L5, 28 Nov):** shared CLI host sink and original event
+projection implemented; typed action results preserve actual service
+codes and bounded local causes. Four 4 MiB segments/session, retain 16
+closed sessions at startup, active locks and private permissions;
+`ZEROGRAVITY_LOG_FILE`, `_FORMAT`, `_LEVEL` override destinations as
+specified in CLI.md. Explicit files are operator-retained. UI exposes
+current destination (native only), timestamp and safe status; history
+inspection is through files/journal, not a new historical UI. Request
+failures observed through the existing transient stream can report a
+gap, not a lossless audit. Raw generation/download/settings errors stay
+suppressed where arbitrary input or credentials could appear. No claim
+of universal third-party error preservation or power-loss durability.
+Actual process qualification passed: stdout isolation, private live
+JSONL, level/format/destination, fallback, safe browser projection,
+real CPU listener error without UI and joined shutdown, native PTY.
+Actual Qwen 0.8B verification: 11/11 files, 1,769,917,190 bytes,
+40 live progress observations, terminal totals exact. Final focused
+Rust/Clippy/default CLI/Web build passed; full assembled gate outstanding.
+
+Actual L5 load reproduction used original cache, full-feature debug
+CLI, 1024 context, 3 output, one worker/active request. Metadata-only
+Gemma 4cd7a8f5 lacks weights; full Gemma ba32b769 was refused by current
+GGUF-oriented route, not proven corrupt. Without runtime SDK paths,
+CUDA had no eligible bound CUDA device, Auto selected HIP and HIP
+reported unavailable. With existing Nix CUDA13.5/CCCL/NVRTC/cuBLAS and
+ROCm7.2.4/rocBLAS and matched glibc loader, CUDA on RTX3060 SM86 at
+0000:01:00.0 loaded original Qwen 0.8B d7c7bf56 and completed 11 input /
+3 output tokens, length finish, original unload and joined retirement.
+HIP on 0000:05:00.0 reached real workspace/native/root admission:
+503 resource_exhausted, requested 9,885,299,712, available
+8,870,966,887 bytes. No allocation-limit workaround or silent fallback.
+This reproduces comparable current failures; older lost logs and the
+user's exact earlier process environment are not recoverable.
+Run-local validated launcher `target/ux11c-l5-launch.sh --offline`
+uses existing store paths (not a durable package fix). No install,
+service enablement, downloads or deployment performed.
+
+**D (next):** exact source/route eligibility and actionable refusal/preflight
 from the existing planner, consistent menu/keyboard/Web enforcement.
 Metadata-only snapshots lack weight payloads; present actual missing
 role/refusal and supported acquisition/inspection actions. A complete
 unverified snapshot can be loadable because load authenticates its own
 reader; verification is not execution admission. Preserve real memory
-and backend eligibility, no silent downgrade or automatic acquisition.
+and backend eligibility, no silent downgrade or automatic acquisition. Separate
+metadata-only missing roles from valid original Safetensors families
+without a qualified consumer. Distinguish compiled backend from usable
+runtime/device and actual memory admission. Close the Nix/default
+launch environment gap with existing pinned runtime dependencies and
+verified installed-package behavior, not hard-coded host paths in
+production. Any new acquisitions require approval. Auto policy must
+use actual eligibility; no relabeling of unsupported Gemma or HIP
+capacity refusal as a successful load. Recheck load/serve/menu action
+consistency; then resume measured P3D.
 
 ## 1. Intent
 
diff --git a/docs/CLI.md b/docs/CLI.md
index 47ec3bcd..407d1e9f 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -194,11 +194,58 @@ selected value in the original YAML form. Enter retains direct YAML
 value editing; raw document repair remains available. Logs Level and
 Component choices are in the pane menu (Alt+l/f, uppercase Alt+L/F
 retain cycling). Click a log row or select it with arrows; Enter,
-its ellipsis or right-click opens the exact safe operational entry.
+its ellipsis or right-click opens the exact operational entry (bounded local
+causes are native-only; browser details use the safe projection).
 Selecting/scrolling off tail pauses the bounded view; End resumes.
 Filtering is client-local and does not trigger any
 provider acquisition or runtime action.
 
+### Operational logs
+
+One-off commands keep their primary output on stdout and diagnostics on
+stderr; they do not create a session log by default. Interactive TUI and
+standalone Web control hosts write private JSONL session logs under
+`$XDG_STATE_HOME/abird/zerogravity/logs` (default
+`$HOME/.local/state/abird/zerogravity/logs`). The native Logs view shows
+its current destination and any sink failure. A standalone Web host
+reports the destination on stderr. Attached Web clients share the host's
+log owner, not another writer or runtime.
+
+Each session owns a separate locked directory and four rotating 4 MiB
+segments. New sessions prune recognized older closed sessions beyond
+16; live sessions and unrelated files are preserved. Files are flushed
+for live readers and synchronized at rotation and joined shutdown.
+Records include UTC timestamps, process-local sequence, elapsed time,
+component, action/source correlation, real progress and typed failure
+details where available. The 128-entry UI ring is a bounded recent view,
+not a history browser. Inspect older retained JSONL segments directly.
+A transient event-stream gap is reported rather than concealed. No log
+can reconstruct errors from older sessions that never persisted them.
+
+Foreground `serve` emits continuous plain timestamped stderr, including
+request failures even with no UI attached. The NixOS service directs
+stdout/stderr to journald; use `journalctl -u zerogravity -f` for live
+service diagnostics. Service enablement and journal retention remain
+operator-owned.
+
+Optional environment overrides:
+
+- `ZEROGRAVITY_LOG_FILE=/absolute/private/path` selects an explicit
+  append-only file (one concurrent writer, operator-managed retention).
+  `stderr` selects the stream; redirect it away from the TUI terminal
+  before use. The parent directory must already exist for explicit files.
+- `ZEROGRAVITY_LOG_FORMAT=jsonl|text` chooses an explicit file or stream
+  format. Automatic interactive session files always use JSONL.
+- `ZEROGRAVITY_LOG_LEVEL=info|warn|error` sets the destination threshold
+  (default `info`); the live view can filter its own bounded ring.
+
+Local causes are bounded and sanitized; generation/download/settings
+failures that could contain private input use safe typed details instead.
+Prompts, generated responses and credentials are not event payloads.
+The Web/HTTP projection never exposes the local cause chain or session
+file path. These logs are operational observations, not an exhaustive
+audit trail. Unknown load totals remain unknown.
+
 Text forms and the raw editor accept click-to-place caret, drag selection,
 Shift+arrow selection, bounded paste/replacement, PageUp/PageDown and
 mouse wheel/scrollbar scrolling. Ctrl-U clears, Ctrl-A/E move to the
```

### ac35fb14 feat(ux): qualify source routes and wire native GPU package runtime

```text
ac35fb14b8dcc059deeede24cecba8712decf9da
2026-11-28T02:40:13Z
feat(ux): qualify source routes and wire native GPU package runtime

M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/README.md
M	.agents/plans/cli-device-routing/TODO.md
M	.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
M	crates/zerogravity-artifacts/src/cache/manifest.rs
M	crates/zerogravity-artifacts/src/cache/mod.rs
M	crates/zerogravity-cli/src/resident.rs
M	crates/zerogravity-cli/src/run_cli/qwen_source.rs
M	crates/zerogravity-cli/src/run_cli/source.rs
M	crates/zerogravity-cli/src/tui.rs
M	crates/zerogravity-cli/src/tui/controls.rs
M	crates/zerogravity-cli/src/tui/library.rs
M	crates/zerogravity-cli/src/web/wire.rs
M	crates/zerogravity-cli/tests/run_unified.rs
M	crates/zerogravity-cli/web/dist/app.js
M	crates/zerogravity-cli/web/src/library.jsx
M	crates/zerogravity/src/control/cache.rs
M	crates/zerogravity/src/prepare/source.rs
M	docs/CLI.md
M	flake.nix
M	nix/default.nix
M	nix/dev.nix
A	nix/gpu-runtime.nix
M	nix/native.nix
```

```diff
diff --git a/.agents/docs/CURRENT_HANDOFF.md b/.agents/docs/CURRENT_HANDOFF.md
index cb2c35e9..7ea68d90 100644
--- a/.agents/docs/CURRENT_HANDOFF.md
+++ b/.agents/docs/CURRENT_HANDOFF.md
@@ -59,7 +59,68 @@ No additional canonical IR, conversion pipeline or compiler dependency in
 Phase 1. Older next-step performance notes below describe
 reusable work and measured history, not precedence over this order.
 
-### Current checkpoint — UX-11C operational logging and L5 reproduction (28 Nov)
+### Current checkpoint — UX-11D source eligibility and native package (28 Nov)
+
+Recovered interrupted D work on L5 main, including owned staged runtime
+module. Preserve unrelated Cargo.toml and programmable-service planning.
+Canonical planner and both control clients share declared source layout
+and exact approved-source classification. Missing weights and unknown
+original Safetensors get source-route refusal instead of misleading
+GGUF role corruption. Model-specific choices reflect compiled candidate
+routes, not an admission permit; native menu/keyboard and Web follow
+the same structural refusal. Actual loader authenticates independently.
+Original CUDA checks real driver/compiler binding and memory; HIP
+checks runtime and exact physical device 0 before selection. Auto
+reports unavailable alternatives, preserves measured bounds, and
+does not silently change route after selection. Native numerical policy
+requires ROCm. Existing public backend-not-compiled code preserved.
+
+Nix x86-64 Linux default now selects full Cargo defaults; portable
+CPU and cross releases remain separate. Shared gpu-runtime module
+defines immutable CUDA/CCCL headers, HIP device libs, library and
+compiler paths, runtime wrapper and GPU dev shell. Cudarc build SDK
+version follows pinned CUDA (12090). Evaluated actual native/portable
+derivations and wrapper contract. Not a realized native package:
+pinned CUDA12.9/ROCm7.2.3 and build closure unavailable on L5, offline
+plan required 3457 derivations; own acquisition attempt cancelled.
+Do not change flake.lock, host drivers, installed app or services.
+Host-local validation uses existing CUDA13.5/ROCm7.2.4, separate from
+the pinned package. Run-local launcher target/ux11d-l5-launch.sh
+targets retained full build, not a packaged install.
+
+Recovered focused validation: cache transactions 18/0; final combined
+CPU frontend 70/0/3, run_unified 7/0/1 (actual CPU equivalence and
+source refusal included). Final full-feature CLI 72/0/3. Strict
+Clippy full defaults and cache+UI, cache-only, CPU+serve, serve+cache
+passed after feature-variant correction. Actual Web HTTP and native
+PTY shell/settings/appearance/mouse/controls/editor/ergonomics pass;
+Web assets rebuilt/tested. Nix eval, format and diff checks pass.
+Logs target/ux11d-recovered-gate.log, ux11d-final-gate.log,
+ux11d-lint-retry.log, ux11d-frontend-process.log, package-contract2.json.
+Full assembled project gate remains open.
+
+Actual L5 control-host reproduction: exact cached metadata Gemma
+4cd7a8f5 and full Gemma ba32b769 refused with unsupported_source_route
+and distinct missing-weight/original-format causes. All three GPU
+policy attempts without runtime environment refused before load;
+Auto reports both unavailable bindings instead of choosing unusable
+HIP. Model inventory execution choices agree. Configured HIP reaches
+actual capacity refusal 503 resource_exhausted, required 9885299712,
+available 8870966887, no published model. Configured Auto then selected
+CUDA device 0 on L5 RTX3060, loaded original Qwen 0.8B d7c7bf56,
+11 input +3 actual output tokens, length finish (165.007s cold debug
+run, not performance evidence). Original unload and joined host
+retirement; final NVIDIA37MiB/idle, no compute/KFD owner. Actual
+inventory and both host lifecycles passed (target/ux11d-l5-repro.log).
+Use bash target/ux11d-l5-launch.sh --offline for the retained local
+full-feature executable and existing toolkits. Not an installed package.
+
+Remaining: pinned package realization/ordinary packaged physical
+qualification, full assembled gate, then P3D measured temporal/GDN
+and attention regions. Do not repeat accepted local canaries just
+because the pinned package closure is missing.
+
+### Prior checkpoint — UX-11C operational logging and L5 reproduction (28 Nov)
 
 Source-authoring only L5, one persistent main checkout. Preserve unrelated
 Cargo.toml debug profile and root README. User requested live logs,
diff --git a/.agents/plans/README.md b/.agents/plans/README.md
index decffa03..c2ed4aa5 100644
--- a/.agents/plans/README.md
+++ b/.agents/plans/README.md
@@ -18,7 +18,7 @@ The latest [comprehensive takeover through OA-7D](../docs/FULL_COMPREHENSIVE_HAN
 work and the recovered OA-7E work. The
 [OA-7E takeover prompt](../docs/NEXT_AGENT_2026-11-27_OA7E.md) is historical;
 OA-7E landed at signed 1585b579, actual learned SDK and assembled gate passed.
-User-priority [UX-11 A/B/C presentation and operational diagnostics](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) landed; next D source-aware action guidance and durable runtime launch environment. L5 configured CUDA original 0.8B generation passed; actual HIP capacity refusal remains. Focused C gates passed; full assembled gate outstanding. Pause measured ROCm work at P3C; do not reopen accepted operator evidence.
+User-priority [UX-11 A/B/C/D presentation, diagnostics and source-aware launch](cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation) source implementation landed at the D checkpoint. Focused CLI/UI/runtime validation passed; pinned native Nix package realization and complete assembled gate remain open. Actual L5 GPU environment and eligibility diagnosis in CURRENT_HANDOFF. Pause measured ROCm work at P3C; resume after outstanding qualification without reopening accepted operator evidence.
 Prior unit: [Phase 3 ROCm readiness](FULL_IMPLEMENTATION_PLAN.md#3-rocm--match-vllm-first) on X2 after bounded Phase 2 acceptance and [OA-10 closeout](serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md#oa-10--compatibility-closeout).
 P3A ordinary cold cohort/exact device envelope and comparator usage
 completeness implemented at 50f6e276; X2 exact commit sync and locked
diff --git a/.agents/plans/cli-device-routing/TODO.md b/.agents/plans/cli-device-routing/TODO.md
index 45051e2b..14f9c777 100644
--- a/.agents/plans/cli-device-routing/TODO.md
+++ b/.agents/plans/cli-device-routing/TODO.md
@@ -558,13 +558,26 @@ Design: [TUI polish follow-up](../cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).
   Focused process, Rust, strict feature-specific Clippy and Web gates
   passed; assembled process regression wired and passed.
   Full assembled gate remains open. See current handoff for exact scope.
-- [ ] D next: source-aware runnable/refusal guidance and action
-  consistency using original planner; distinguish absent payloads from
-  unsupported original family, compiled backend from usable runtime,
-  actual capacity refusal from missing SDK. Durable Nix/default launch
-  environment, not run-local store-path launcher; no implicit acquisition,
-  deployment, verification prerequisite or inventory-derived fallback.
-  Close assembled gate and return to measured P3D.
+- [x] D source-aware guidance: shared manifest layout and canonical
+  route classification; TUI/Web compatible choices and structural
+  action refusals; actual planner differentiates missing payload,
+  unsupported format/consumer and unavailable runtime. Auto checks
+  CUDA compiler/binding and exact HIP PCI before selection; native
+  numerical policy requires HIP. No post-selection fallback or
+  metadata-derived admission.
+  Actual L5 Web inventory, missing/unsupported source refusals,
+  unavailable plain GPU bindings, configured HIP exact resource
+  refusal and configured Auto->CUDA original 0.8B generation passed;
+  native PTY/Web, focused integration and strict lint passed.
+- [x] D native Nix launch contract: x86-64 Linux default uses Cargo
+  defaults, portable CPU packages separate; shared pinned GPU SDK
+  paths/header view/library closure, matching cudarc SDK version,
+  normal wrapped launch. Actual derivation evaluation passed.
+- [ ] D remaining package qualification: realize pinned native
+  package and exercise ordinary packaged startup/physical load.
+  Missing CUDA12.9/ROCm7.2.3 and build closure (3457 derivations in
+  offline plan); no lock changes or implicit acquisitions.
+  Complete assembled gate and return to measured P3D.
 
 ### Other deferred work
 
diff --git a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
index 9d9e8370..03a6c9bc 100644
--- a/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
+++ b/.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
@@ -139,7 +139,7 @@ Run-local validated launcher `target/ux11c-l5-launch.sh --offline`
 uses existing store paths (not a durable package fix). No install,
 service enablement, downloads or deployment performed.
 
-**D (next):** exact source/route eligibility and actionable refusal/preflight
+**D (source and launch contract implemented):** exact source/route eligibility and actionable refusal/preflight
 from the existing planner, consistent menu/keyboard/Web enforcement.
 Metadata-only snapshots lack weight payloads; present actual missing
 role/refusal and supported acquisition/inspection actions. A complete
@@ -156,6 +156,43 @@ use actual eligibility; no relabeling of unsupported Gemma or HIP
 capacity refusal as a successful load. Recheck load/serve/menu action
 consistency; then resume measured P3D.
 
+D implementation: manifest role/format layout observation shared by
+canonical planner, TUI and Web. Exact approved original Qwen identity
+stays separate from GGUF; unknown original Safetensors sources do not
+fall through to ambiguous GGUF role validation. Missing weights and
+unsupported source routes receive an actionable refusal, not a claim
+of content corruption. Compatible explicit execution choices are
+filtered by source route, compiled backend and existing target limits.
+Native menu/keyboard use the same structural refusal; actual worker
+revalidates from the selected source. No metadata-only admission.
+Original CUDA preflight includes compiler environment; HIP observes the
+selected physical device 0, not merely AMD DRM presence. Auto retains
+measured resource limits and explains unavailable routes. Native
+numerical policy selects HIP or refuses; no post-selection fallback.
+
+Nix x86-64 Linux default now builds Cargo defaults; portable CPU
+package/cross assets remain separate. Shared pinned GPU runtime module
+supplies immutable CUDA/CCCL include view, CUDA/HIP/ROCm paths, HIP
+device libraries and loader paths; same SDK version in cudarc build
+and development shell. Actual evaluated derivations prove feature and
+wrapper contract. Full pinned package realization remains open: offline
+build planned 3457 derivations with missing pinned CUDA12.9/ROCm7.2.3
+outputs; own build cancelled rather than expand acquisition. Current
+host-local 13.5/7.2.4 runtime is not package realization evidence.
+
+Recovered D qualification: actual L5 metadata-only/full Gemma refusal
+and compatible source-specific inventory choices; raw development
+binary reports both unavailable Auto alternatives, configured HIP
+refuses exact 9885299712/8870966887 byte resource envelope. Configured
+Auto selects CUDA and generates 11+3 tokens on original Qwen 0.8B,
+original unload/join and physical retirement passed. All six native
+PTY groups and real Web host fixture passed. Focused combined CPU
+frontend 70/0/3, CLI integration 7/0/1, cache transactions 18/0,
+full-feature CLI 72/0/3 and strict feature-specific Clippy. No
+changed numerical contract or full assembled/package realization
+claim.
+
+
 ## 1. Intent
 
 **26 Nov user-directed minimalism — toolbar-free, object-first.**
diff --git a/docs/CLI.md b/docs/CLI.md
index 407d1e9f..acf7f385 100644
--- a/docs/CLI.md
+++ b/docs/CLI.md
@@ -5,6 +5,27 @@ cache and configuration authority. Use `zerogravity help COMMAND` for
 the compiled binary's current options. Feature availability is not a
 promise of model or hardware qualification.
 
+### Native Nix package
+
+On x86-64 Linux, the default Nix package builds the normal CPU, CUDA,
+ROCm and Vulkan features and the supported model/control frontends.
+Its launcher supplies the pinned runtime libraries, CUDA/CCCL headers
+and HIP device libraries without a development shell. CUDA compiler
+bindings use the version of the pinned SDK. Host driver modules, device
+access, source support and resource admission remain independent
+requirements.
+
+```sh
+nix run .# -- --offline
+nix run .# -- --format json doctor
+nix build .#default
+```
+
+The `portable` Nix package and existing cross-platform release assets
+retain their portable CPU feature set. Native package realization may
+need additional pinned Nix dependencies; it does not acquire model
+weights. Explicit GPU runtime environment overrides remain supported.
+
 ## Start and run
 
 ```sh
@@ -157,8 +178,18 @@ stages, elapsed time, observed verification/download counters and
 the most recent matching action outcome. Related repository pulls
 are not exact snapshot operations. Verification reports bytes hashed
 and files authenticated separately; inventory/verification does not
-grant execution. Actual loaded backend/device comes from the runtime
-registration. No fabricated load percentage or persistent task history. Details in the context menu (Alt-D)
+grant execution. The canonical text planner and Models view share a
+metadata-only route classification: missing weight payloads, unsupported
+original Safetensors source, role-bound GGUF candidate, or approved
+original Qwen source. Known structural refusals disable Load/Run and
+Load for Serve but leave inspection, verification and cache actions
+available. Model-specific execution choices omit unsupported backends;
+a candidate is never a memory-fit or authentication guarantee.
+Auto checks the actual CUDA compiler/runtime binding and HIP device
+identity before choosing a route; native numerical selection requires
+ROCm. After selection, admission and source loading may still refuse
+without silently trying a different device or numerical contract.
+Actual loaded backend/device comes from the runtime registration. No fabricated load percentage or persistent task history. Details in the context menu (Alt-D)
 opens exact metadata, full digest/revision, raw bytes and last action
 result without executing inspection or verification. Disabled actions
 cannot activate; changed observations require choosing again.
```

## Appendix C — original architecture and full engineering document map

Exact original architecture contract from predecessor §3 (current error and acceptance updates in main body supersede historic wording).

## 3. Original design and architecture to preserve

The [October 10 master plan](../../../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[vision](../../../docs/VISION_SCOPE_AND_PRINCIPLES.md), [modular reference architecture](../../../docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md),
original engineering specifications and critical review define the design
from the beginning. First reachable Git commit is October 13
be95424837deb7919adf34503db71d27d3ad3adb. Appendix E preserves the detailed
previous architecture explanation verbatim; earlier Phase 1 packs preserve
the original design evolution and decisions. This summary does not replace
their source/numerical/lifetime contracts.

### 3.1 One fabric; four distinct concerns

![Execution architecture](../../../../docs/architecture-overview.svg)

| Concern | Authority |
| --- | --- |
| Fabric/runtime | Model lifecycle, original catalog/registration, admission, placement, scheduling, batching, pipelines, persistent state, publication and serving |
| Model semantics/planning | Verified source-bound computation and task, learned roles/axes, typed shapes/regions/state effects, numerical/quality profile |
| Implementations | Native composed ops, mature vendor math, specialized kernels, captured commands or compiled closed regions/whole programs |
| Backends | CPU, CUDA, HIP/ROCm, Vulkan and future devices; physical memory, command submission, readiness and completion |

Do not conflate operator libraries, graph compilers, artifact formats and
physical backends. Prefer actual mature math (cuBLAS/Lt, CUTLASS, cuDNN,
FlashAttention/FlashInfer where qualified; rocBLAS, hipBLASLt, CK, MIOpen
and suitable HIP primitives; qualified Vulkan cooperative-matrix/shader
implementations and existing CPU optimized/reference operations).
Optional concrete MIGraphX/TensorRT/IREE/ONNX Runtime integrations are
later Phase 6, not dependencies of native CUDA/ROCm/Vulkan. No new
provider is granted by recognizing a format or compiling a library.

### 3.2 Source, semantics and executable lowering

Original HF configuration/tokenizer/processor/indexed Safetensors and
GGUF metadata/codecs/weight tensors are primary. Transformers describes
an architecture/software ecosystem; Hugging Face is source/distribution,
not a storage format. Verify original identities/roles/axes/quantization;
no implicit conversion, remote model code, mandatory Python or mandatory
ONNX conversion. Source eligibility independent of device execution.

Two enduring execution representations: (1) authoritative semantic
ModelProgram/ForwardPlan, mathematical/task regions and state effects;
(2) prepared physical executable and original source/resource owners.
Artifact input and provider-local compiler graphs are not alternative
canonical IRs. Native ModelAssembly/regions and multi-model TaskPipeline
are distinct concerns; compositional descriptions do not create a second
runtime. Select a provider during cold preparation or qualified
committed-root switch. Pre-enqueue miss may take already-qualified
decomposition or refuse; submitted uncertainty cannot be retried
against the same root by silently changing provider.

Direct typed-region lowering is independent of external graph import.
MIGraphX/TensorRT preferably construct from verified regions through
native APIs. Optional ONNX import/ORT needs authenticated graph/weights,
layout, precision, state, effects and resource contracts; IREE suitable
lowered computation. SDK-free scaffold accepted only for bounded seam.

### 3.3 Non-negotiable state and physical ownership

One logical StateRoot publisher per session. Device work creates private
candidates and readiness, not logical commits. All required KV/recurrent/
conv state domains publish a compatible frontier before visible output.
Cancellation/failure cannot leak provisional output/state; uncertain
completion fences/quarantines the original physical owners until actually
safe. Immutable source/backing/range/lease provenance remains authority;
aliases/readers retain real owners; independent mutable session state is
private. Complete-domain compatibility for prefix/cache/COW/page reuse.

One physical ResourceArbiter. Account persistent/context/workspace/
transfer and synchronization costs; explicit headroom, real UMA overlap.
No implicit reclamation or hidden memory grant. Backend adapters own
submission and completion; shared/external views conditional on actual
capability. No new allocator, model registry, scheduler or execution IR.
Separate reference arithmetic/native profile, quality, source compatibility,
physical readiness, feature compilation and serving/performance acceptance.
One fair worker/cohort/scheduler with shared prefill, independent
continuations, paged/hybrid state, feedback, MTP, placement and task
pipeline contracts.

Read [invariants](../../../docs/INVARIANTS_AND_FAILURE_SEMANTICS.md),
[state](../../../docs/STATE_CACHE_AND_TRANSACTIONS.md), [resource/commands](../../../docs/ASYNC_RESOURCE_COMMAND_IR.md),
[execution spine](../../../docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
[regions](../../../plans/pipeline-composition/REGIONS_AND_PROFILES.md),
[correctness policy](../../../plans/numerics-and-context/CORRECTNESS_POLICY.md).
The previous comprehensive handoffs preserve all accepted foundation
slices and exact provider/capture/persistence decisions.

### 3.4 Current typed failure contract (supersedes historical coarse translation)

| Core category | Meaning |
| --- | --- |
| Malformed | Actual source/artifact validation failure |
| InvalidInput | Invalid request/configuration/input rather than artifact corruption |
| Unsupported | Backend, device, route or capability unavailable |
| Limit | Configured/static bounds, arithmetic overflow, quotas |
| Resource(ResourceLimit) | Actual measured admission refusal; operation/resource/requested and available bytes/scope |
| State | Invalid lifecycle/internal state |
| Io | Original underlying cause |

In-process ServiceError keeps typed origin through Arc on error path,
including shared conversions, resource amounts and I/O causes. For
synthetic service errors use stable code, then status fallback; never
invent a budget or infer artifact corruption from HTTP 400. The previous
A1 message "malformed model artifact" for missing compiled backend was
misclassification. Original-source Qwen needs eligible CUDA or HIP,
not default CPU/Vulkan; SM89 is not automatically qualified by compiling
CUDA. Preserve actual source and device policy, not merely nicer errors.
No string parsing as admission/fallback policy.

HTTP and SSE preserve status/code/type with fixed safe public message
by default. Optional error.details adds status, code, category, measured
bytes and OS code where available, plus bounded diagnostic text/causes
only after explicit trusted listener setting and valid bearer auth.
Pre-auth/framing/connection refusal never exposes diagnostic text.
The existing bounded control event ring/logs carries safe FailureDetails
tagged by listener generation; arbitrary raw paths/credentials/prompts
not stored in the shared operational ring. Full native diagnostic retained.
See §5 and the previous UX-P-M1 pack Appendix D.14 for the original
diagnostics landing. The native diagnostic setting is not browser
safe-editable. Future public serving must not expose trusted debug text
to ordinary clients.


### Retained historical packs and engineering documents

Every file below remains the source for its contents. Prior snapshots are historical, not active instructions. The separate programmable-service documents remain separately owned.

- [.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](../../../docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md](../../../docs/ASYNC_RESOURCE_COMMAND_IR.md)
- [.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](../../../docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [.agents/docs/COST_MODEL_AND_AUTOTUNING.md](../../../docs/COST_MODEL_AND_AUTOTUNING.md)
- [.agents/docs/CURRENT_BASELINE.md](../../../docs/CURRENT_BASELINE.md)
- [.agents/docs/CURRENT_HANDOFF.md](../../../docs/CURRENT_HANDOFF.md)
- [.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](../../../docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md](../../../docs/DEVICE_KERNEL_AND_CODEGEN.md)
- [.agents/docs/DISTRIBUTED_PARALLELISM.md](../../../docs/DISTRIBUTED_PARALLELISM.md)
- [.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](../../../docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](../../../docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [.agents/docs/EXAMPLE_EXECUTION_TRACES.md](../../../docs/EXAMPLE_EXECUTION_TRACES.md)
- [.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](../../../docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md](../../../docs/FORMATS_QUANTIZATION_AND_LOADING.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](../../../docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](../../../docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md](../../../docs/INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](../../../docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md](../../../docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [.agents/docs/MEMORY_RESIDENCY_AND_IO.md](../../../docs/MEMORY_RESIDENCY_AND_IO.md)
- [.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](../../../docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](../../../docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md](../../../docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](../../../docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md](NEXT_AGENT_2026-11-26_UX9C.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md](NEXT_AGENT_2026-11-26_UX_P4B.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md](NEXT_AGENT_2026-11-27_OA4C.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md](NEXT_AGENT_2026-11-27_OA7E.md)
- [.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](../../../docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](../../../docs/NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](../../../docs/OPERATOR_AND_FUSION_CATALOG.md)
- [.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](../../../docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](../../../docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](../../../docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](../../../docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [.agents/docs/RUNTIME_SERVING_AND_UX.md](../../../docs/RUNTIME_SERVING_AND_UX.md)
- [.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md](../../../docs/RUST_WORKSPACE_AND_ENGINEERING.md)
- [.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md](../../../docs/SCHEDULER_BATCHING_AND_SPECULATION.md)
- [.agents/docs/SECURITY_AND_RELIABILITY.md](../../../docs/SECURITY_AND_RELIABILITY.md)
- [.agents/docs/SEMANTIC_IR_AND_COMPILER.md](../../../docs/SEMANTIC_IR_AND_COMPILER.md)
- [.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md](../../../docs/STATE_CACHE_AND_TRANSACTIONS.md)
- [.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](../../../docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [.agents/docs/TERMINOLOGY.md](../../../docs/TERMINOLOGY.md)
- [.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](../../../docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](../../../docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](../../../docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](../../../docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md](../../../docs/VISION_SCOPE_AND_PRINCIPLES.md)
- [.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](../../../docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)
- [.agents/plans/CURRENT_STATUS_AND_TRACKING.md](../../../plans/CURRENT_STATUS_AND_TRACKING.md)
- [.agents/plans/EXPERIMENT_PROGRAM.md](../../../plans/EXPERIMENT_PROGRAM.md)
- [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../../../plans/FULL_IMPLEMENTATION_PLAN.md)
- [.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../../../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [.agents/plans/IMPLEMENTATION_ROADMAP.md](../../../plans/IMPLEMENTATION_ROADMAP.md)
- [.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../../../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../../../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [.agents/plans/README.md](../../../plans/README.md)
- [.agents/plans/RELEASE_ACCEPTANCE_GATES.md](../../../plans/RELEASE_ACCEPTANCE_GATES.md)
- [.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../../../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [.agents/plans/TODO.md](../../../plans/TODO.md)
- [.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../../../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [.agents/plans/cli-device-routing/README.md](../../../plans/cli-device-routing/README.md)
- [.agents/plans/cli-device-routing/TODO.md](../../../plans/cli-device-routing/TODO.md)
- [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../../../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../../../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../../../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../../../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../../../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../../../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../../../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md](../../../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [.agents/plans/cpu-gpu-optimization/TODO.md](../../../plans/cpu-gpu-optimization/TODO.md)
- [.agents/plans/distributed-execution/TODO.md](../../../plans/distributed-execution/TODO.md)
- [.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../../../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../../../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../../../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../../../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [.agents/plans/fabric-vnext-transition/HANDOFF.md](../../../plans/fabric-vnext-transition/HANDOFF.md)
- [.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../../../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../../../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../../../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [.agents/plans/fabric-vnext-transition/README.md](../../../plans/fabric-vnext-transition/README.md)
- [.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../../../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md](../../../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [.agents/plans/fabric-vnext-transition/TODO.md](../../../plans/fabric-vnext-transition/TODO.md)
- [.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../../../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [.agents/plans/fabric-vnext/HANDOFF.md](../../../plans/fabric-vnext/HANDOFF.md)
- [.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../../../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../../../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../../../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [.agents/plans/fabric-vnext/README.md](../../../plans/fabric-vnext/README.md)
- [.agents/plans/fabric-vnext/TODO.md](../../../plans/fabric-vnext/TODO.md)
- [.agents/plans/memory-and-streaming/README.md](../../../plans/memory-and-streaming/README.md)
- [.agents/plans/memory-and-streaming/TODO.md](../../../plans/memory-and-streaming/TODO.md)
- [.agents/plans/model-acquisition/README.md](../../../plans/model-acquisition/README.md)
- [.agents/plans/model-acquisition/TODO.md](../../../plans/model-acquisition/TODO.md)
- [.agents/plans/model-execution/README.md](../../../plans/model-execution/README.md)
- [.agents/plans/model-execution/TODO.md](../../../plans/model-execution/TODO.md)
- [.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md](../plans/populated-hip-serving/TODO.md)
- [.agents/plans/multimodal/TODO.md](../../../plans/multimodal/TODO.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../../../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md](../../../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [.agents/plans/numerics-and-context/TODO.md](../../../plans/numerics-and-context/TODO.md)
- [.agents/plans/pipeline-composition/FORMATS.md](../../../plans/pipeline-composition/FORMATS.md)
- [.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../../../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [.agents/plans/pipeline-composition/README.md](../../../plans/pipeline-composition/README.md)
- [.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md](../../../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../../../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md](../../../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [.agents/plans/pipeline-composition/TODO.md](../../../plans/pipeline-composition/TODO.md)
- [.agents/plans/platform-and-release/TODO.md](../../../plans/platform-and-release/TODO.md)
- [.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../../../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [.agents/plans/programmable-service/README.md](../../../plans/programmable-service/README.md)
- [.agents/plans/programmable-service/TODO.md](../../../plans/programmable-service/TODO.md)
- [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../../../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../../../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md](../../../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../../../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [.agents/plans/serving-and-speculation/README.md](../../../plans/serving-and-speculation/README.md)
- [.agents/plans/serving-and-speculation/TODO.md](../../../plans/serving-and-speculation/TODO.md)
- [.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md](../../../docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md](../docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md](../docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md](../../../docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md](../../../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md](../docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../../../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md](../../../docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md](../../../docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md](../../../docs/prior-art/RESEARCH_SOURCE_ATLAS.md)
- [.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md](../../../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md](../../../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)
- [.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md](../../../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md](../../../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md](../../../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md](../../../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md](../../../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md](../../../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md](../../../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md](../../../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md](../../../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md](../../../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md](../../../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md](../../../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md](../../../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md](../../../docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md](../../../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md](../../../docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md](../../../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md](../../../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md](../../../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md](../../../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md](../../../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md](../../../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md](../../../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md](../../../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)
- [docs/CLI.md](../../../../docs/CLI.md)
- [docs/DEVELOPMENT.md](../../../../docs/DEVELOPMENT.md)
- [docs/ENGINEERING_SPECIFICATION.md](../../../../docs/ENGINEERING_SPECIFICATION.md)
- [docs/OPENAI.md](../../../../docs/OPENAI.md)
- [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [docs/README.md](../../../../docs/README.md)
- [docs/REFERENCES.md](../../../../docs/REFERENCES.md)
- [docs/WHITEPAPER.md](../../../../docs/WHITEPAPER.md)

### Open-work navigation snapshot

All unchecked/active/blocked markers in live plan/specification Markdown (excluding archived and separate programmable-service implementation ownership); include the actual following indented lines. Historic checklists do not promote tasks. Review full owning files and live order.

#### [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../../../plans/FULL_IMPLEMENTATION_PLAN.md)

Line 354
```markdown
- [ ] Reconcile model/source/format/codec/task registration and crate boundaries
  against the live Fabric transition. Keep family-specific mathematics in
  model crates, shared mathematical operators in core/shared libraries, and
  physical execution in backends. Remove only obsolete wiring; retain useful
  correct primitives and numerical variants.
```
Line 359
```markdown
- [ ] Preserve one authoritative source-bound `ModelProgram` / `ForwardPlan`
  and prepared physical executable. Typed values, state effects, layouts,
  regions and task dependencies determine valid execution. Distinguish a
  mathematical region, a native ModelAssembly and a multi-model TaskPipeline.
  Recursive composition is a semantic/planning view, not a recursive second
  runtime.
```
Line 365
```markdown
- [ ] Complete the existing `RegionExecutionProvider` / `PreparedExecutable`
  / `ExecutableBundle` seam for closed regions and whole-model regions.
  Preserve the original model/source identity, numerical contract, shape
  constraints, input/output bindings and state effects. No arbitrary
  subgraph replacement that bypasses the authoritative plan.
```
Line 370
```markdown
- [ ] Separate cold policy from physical capability: explicit backend,
  implementation/provider identity, numerical/approximation profile,
  execution mode and resolved region choices. Select a qualified executable
  at preparation or an explicitly supported committed-root boundary. Shape
  misses use a qualified pre-enqueue decomposition or refuse. Submitted
  failures cannot be retried as another provider on the same root.
```
Line 413
```markdown
- [ ] Generalize only proven shared mathematical contracts: keep the dense
  seam and add bounded native row-wise, normalization/gating, rotary, attention,
  recurrent, convolution and quantized operators as real consumers require.
  Keep compact row/batch layouts and explicit precision; avoid forcing every
  operator into GEMM or a universal dispatch object.
```
Line 429
```markdown
- [ ] Make borrowed device views and external execution/completion integration
  possible without promising universal zero-copy interop. A provider may
  plan/reuse local intermediate storage inside its admitted region. When it
  cannot import caller buffers or use the original stream, admit its internal
  memory and actual synchronization/transfers explicitly. No provider may
  publish StateRoot, schedule independent sessions or hide unaccounted memory.
```
Line 435
```markdown
- [ ] Keep provider features independently optional. Native execution and all
  primary model loading remain usable with no graph compiler installed.
  Concrete MIGraphX/TensorRT/IREE/ONNX Runtime build, runtime bindings and
  model/region support are Phase 6 work, not foundation exit requirements.
```
Line 442
```markdown
- [ ] Complete shared source acquisition/import/cache, verified shard/index
  and tensor-window identities, license/authorization, exact snapshot
  selection, config/tokenizer/processor/adapter validation and finite
  encoding/codec support. Preserve HF/Xet, GGUF, local and existing remote
  acquisition mechanisms; unsupported providers/format variants refuse
  explicitly. Native weights load without ONNX conversion or remote model code.
```
Line 448
```markdown
- [ ] Preserve one catalog/SDK source-lifecycle authority, transactional cache
  admission, cancellation, download resume, last-reader retirement and safe
  cleanup. Retain source provenance, checked metadata and byte bounds;
  avoid duplicate allocations for aliases and components. Make actual file
  descriptors, mappings and immutable readers the authority.
```
Line 453
```markdown
- [ ] Consolidate pre-Client fit/admission, stable device identity and source
  eligibility. Derive complete cold/prefill/decode/graph/provider/state/
  output cost and headroom from real geometry/physical observations; keep
  UMA overlap and host limits explicit. A typed capacity miss is distinct
  from a lifecycle error. No silent CPU/backend/profile substitution after
  work is submitted.
```
Line 462
```markdown
- [ ] Close shared physical backing/range identity, original leases,
  immutable source readers, actual readiness and event-backed completion/
  quarantine. One ResourceArbiter; optional local allocator strategies and
  provider workspaces may vary under its authority. No global reset or
  reclamation of unrelated owners.
```
Line 467
```markdown
- [ ] Complete the common independent session-state and candidate-publication
  contract across KV, recurrent/conv and all required state domains.
  Paged/hybrid state, complete-domain prefix reuse and COW, bounded snapshots,
  cancellation/recovery and cache compatibility use the same StateRoot.
  Only actual completion and the original authority publish; unknown work
  retains all affected owners and fences the unsafe service.
```
Line 473
```markdown
- [ ] Complete shared resident/paged/streamed tensor materialization and
  transfer-retirement boundaries. Preserve resident direct access with no
  mandatory host dispatch; actual SSD windows, page/weight cache, prefetch,
  bounded async IO and eviction policies mature in later native workloads.
```
Line 477
```markdown
- [ ] Finish model-neutral invocation/cohort, fair worker, batching/refill,
  backpressure, cancellation and task/pipeline control seams. Continuous
  batching, chunked/ragged prefill, speculation/MTP and multi-model placement
  share these owners. Do not grant unqualified execution modes from policy.
```
Line 481
```markdown
- [ ] Preserve typed media ports/clocks, realtime lanes and remote placement/
  transport boundaries without implementing every media codec or network
  topology now. Local single-process execution requires no network.
```
Line 487
```markdown
- [ ] Complete public Rust SDK and standalone serving library contracts;
  CLI/TUI/Web use the same runtime, catalog, configuration and control
  events, not a separate frontend-owned execution path. Keep model and
  backend features orthogonal, ordinary `all` free of diagnostic features,
  backend-only/model-only/serve-only dependency isolation and mixed GPU
  development shell. Integrate provider capabilities without requiring
  optional SDKs in default CPU builds.
```
Line 497
```markdown
- [ ] Close remaining applicable architecture/feature/test-boundary debt.
  Keep source, model arithmetic,
  quality, cancellation, physical readiness, state/root and real execution
  checks distinct. Qualify the existing working native paths; CUDA unresolved
  parity is an explicit gate before CUDA performance, not a pretext for
  starting its optimization campaign ahead of ROCm.
```
Line 503
```markdown
- [ ] Expose a common effective configuration, capabilities, resource
  snapshot, plan/region identity, structured error and execution metrics
  contract. Keep telemetry on demand, bounded and out of hot-path ownership
  decisions where possible. The UI builds on this rather than deriving
  semantics from logs.
```
Line 948
```markdown
- [ ] Establish fresh paired original-source 0.8B/2B/27B baselines
  through the existing owned comparator. Use retained V2 results and
  fresh standalone vLLM cells for engineering direction, not paired
  comparisons. Get quick real C1/C8 feedback; extend the campaign.
```
Line 952
```markdown
- [ ] Native row-wise and attention regions: eliminate unnecessary intermediate
  materialization and exact-reference scalar passes within explicitly
  qualified native arithmetic. Compose complete normalization/residual,
  gating, QK/rotary, attention and recurrent regions; reuse mature native
  kernels/providers where capability and model geometry fit. Keep GDN
  solve/products and source/reference implementations.
```
Line 958
```markdown
- [ ] Use rocBLAS/hipBLASLt for dense products, appropriate CK, MIOpen and
  mature attention/flash-decode kernels, model-specific kernels where needed.
  Select measured GEMV/GEMM, quantized and batch shapes, not one blanket
  provider choice. Native command capture and larger execution regions
  amortize host/actor dispatch, without requiring MIGraphX.
```
Line 963
```markdown
- [ ] Improve genuine shared prefill, independent stateful cohort work,
  continuous ragged refill/regroup, paged/hybrid KV and prefix/COW.
  Device-resident sampling/feedback, overlap, fair scheduling, native
  graph execution where material. Qualify cancellation and state effects.
```
Line 967
```markdown
- [ ] Scale native resident and streamed weights, long context, real
  supported low-bit GGUF/source quantization, KV formats and SSD execution.
  Keep exact/source/native profiles separate; quantify quality against
  reference and compare equivalent precision/workload. Extend family support
  through existing registries and source bindings, not separate model loops.
```
Line 972
```markdown
- [ ] Close the matched performance acceptance below on the required feasible
  AMD cells. Do not wait until the entire grid is green to measure and fix
  the dominant gaps. No actual graph compiler integration in this phase.
```
Line 987
```markdown
- [ ] Revalidate actual current NVIDIA source paths before performance claims.
  Close deterministic C4/B8 identical-lane divergence, independent populated
  all-state-domain correctness and missing approved active-context/2B
  references. Preserve prior physical acceptance only within its scope.
```
Line 991
```markdown
- [ ] Promote the existing owned cuBLAS/cuBLASLt dense adapter into ordinary
  execution through shared geometry and original physical owners. Use native
  tensor-core/CUTLASS and FlashAttention/FlashInfer where they win; preserve
  existing specialized GDN/state and transport alternatives.
```
Line 995
```markdown
- [ ] Reuse ROCm phase's mathematical regions and native execution improvements;
  tune CUDA-specific attention/paging, continuous batching, compact
  device-resident sampling, larger captured graphs and dispatch amortization
  only from actual measurements. Keep pre-enqueue qualified misses distinct
  from unknown native submissions. Production selection must be physically
  accepted, not inferred from diagnostic graph/timing support.
```
Line 1001
```markdown
- [ ] Run matched optimized vLLM through the same public serving campaign on
  approved NVIDIA devices and feasible models/context/concurrency. Extend
  source/GGUF model coverage, native quantization and residency according to
  measured capacity. TensorRT remains optional Phase 6 work.
```
Line 1013
```markdown
- [ ] Reuse shared typed operations, region/shape contracts and device
  lifetime semantics. Close actual Vulkan model execution, independent
  recurrent/KV state, prefill/decode, cohort and resource safety, then
  required CPU/CUDA/HIP-compatible capabilities where available.
```
Line 1017
```markdown
- [ ] Evaluate mature ggml Vulkan cooperative-matrix GEMM implementations,
  capability-gated VK_KHR_cooperative_matrix and vendor variants, portable
  compute shaders for unsupported geometries, and applicable optimized
  quantized/attention kernels. Audit license/provenance and actual backend
  layout compatibility before reuse. No fictional universal Vulkan BLAS
  and no mandatory compute-engine fork.
```
Line 1023
```markdown
- [ ] Compare real model latency, throughput, memory and quality against
  native Vulkan baselines (e.g. llama.cpp/ggml) on the same device/format;
  use matching native/vLLM hardware comparisons only where meaningful.
  No unsupported vLLM Vulkan baseline. Extend Linux and other targets by
  actual capability and package qualification; retain clean backend feature
  isolation. IREE integration is Phase 6.
```
Line 1052
```markdown
- [ ] MIGraphX on HIP: lower native semantic regions through programmatic
  graph construction, qualify runtime/hardware and external device arguments/
  stream interop, compile/prepare a closed FFN or other dense region, then
  compare native and compiled paths at actual model/serving level. Consider
  whole encoders/embeddings/ASR where source format and model semantics fit.
```
Line 1057
```markdown
- [ ] TensorRT on CUDA: lower native semantic regions through programmatic
  network construction, same closed-region/whole-model boundary, compatible
  caller-bound tensor addresses/context memory/stream, admitted engine
  compilation/cache and explicit supported shape/profile. Benchmark a real
  region or conventional model, not another complete LLM serving engine.
```
Line 1062
```markdown
- [ ] IREE: evaluate compiler/HAL interop on supported device targets, in
  particular Vulkan, and compare with the native cooperative-matrix path.
  Verify actual import/export/synchronization before promising zero-copy.
```
Line 1065
```markdown
- [ ] Optional graph import: authenticate ONNX graphs and external weights;
  establish their typed region, numerical and effect contracts through the
  existing source/preparation boundary. ONNX Runtime executes supported
  conventional models, encoder/vision/audio/embedding graphs, with device
  I/O binding or explicitly budgeted materialization. MIGraphX/TensorRT
  import support is independently qualified; it is not a prerequisite for
  direct native-region lowering. Other graph accelerators/TVM only when a
  concrete workload justifies them.
```
Line 1073
```markdown
- [ ] Native/compiled selection happens at admitted preparation, with source,
  numerical/quality, layout, shapes, device/runtime, actual costs and state
  compatibility explicit. Bound compilation/autotune/artifact caches and
  retain useful alternatives. Require actual external-resource lifetime and
  completion; a failed submission never falls back by hiding its failure.
```
Line 1078
```markdown
- [ ] Preserve one engine, state authority, resource fabric and model/pipeline
  interfaces. Whole-model opaque managed remote APIs are TaskService adapters,
  not native kernels or proof of local physical execution.
```

#### [.agents/plans/README.md](../../../plans/README.md)

Line 86
```markdown
- [~] P0 <plan> — @owner — <one-line> — [details](<plan>/README.md)
```
Line 89
```markdown
- [ ] <plan> — [details](<plan>/README.md)
```
Line 126
```markdown
- [ ] <item>
```
Line 127
```markdown
- [ ] <item> — <blocker/reason>
```
Line 131
```markdown
- [ ] <test or gate>
```

#### [.agents/plans/TODO.md](../../../plans/TODO.md)

Line 717
```markdown
- [ ] P1 serving-and-speculation — @pvl — l5 CUDA `.8B`/`2B`, x2 ROCm `.8B`/`2B`/`27B`: source-real correctness/paged/prefix/fused 2/4/8-row cohorts accepted; multi-token prefill + autoregressive refill/regroup now fast under matched opt1. Public CUDA serving passes4K/8K/16K on both small models,0.8B32K has one full pass, and paged2B32K passes32766 tokens in224.80s. Same32K-capacity1024-token A/B is283.22s contiguous-streamed vs28.56s paged-resident (~9.9x). Generic cold-start smart config now jointly resolves Qwen `state_policy` + `cohort_width` from fresh runtime admission: Exclusive=ignore user knobs, Enabled(default)=user values override Auto per knob, Disabled=no Auto; score=resident weights > wider 8/4-row cohort > Contiguous tie. Default2B32K/1024 Auto-selects paged and passes in26.51s exact. Existing `active=8` SDK with cohort width unspecified Auto-selects8 for both Contiguous/user-Paged halves and publishes `{8}` at135.979/133.004 tok/s exact. Nix-realized vLLM0.33.0/cu130 correctness now passes exact local0.8B/2B on L5 without Podman; the frozen wheel graph is store-realized and an optimized CUDA-graph smoke passes, so the retained concurrency=1/4/8/16/32/64 paired matrix is next on L5 before the exact-commit X2 ROCm campaign. Independent populated all-state-domain closure remains open; X2 ROCm remains environment-gated — [details](serving-and-speculation/TODO.md)
```
Line 718
```markdown
- [~] P1 numerics-and-context — @pvl — exact prefill 47 + decode 48–50, lifecycle/capacity and final gate pass; active-context/2B reference inputs missing — [details](numerics-and-context/TODO.md)
```
Line 719
```markdown
- [~] P1 memory-and-streaming — @pvl — 32K storage/execution policy is materially closed:0.8B32K has one full public-SDK pass;2B32K passes the full32766-token retained cell with Paged64/64, and canonical default startup Auto-selects paged when contiguous would stream. Final CUDA admission independently clamps provider capacity to original-actor live free VRAM while preserving configured headroom. CUDA-forward source-page transfer now retains the verified `TensorWindow` itself through the existing checkpoint and uses the original actor's bounded owned-window H2D directly, removing the superseded pinned/Bytes copy chain. Matched 2B/32K prompt48 streamed feedback is38.46s vs39.36s at `b839920`; cache-promotion41.00s, moved-pinned44.88s and direct-SSD/cache-bypass41.77s variants were rejected. A same-tree one-page CUDA retirement-ring Qwen A/B is rejected at39.281s vs38.323s serial (~2.5% slower); production remains serial at that boundary and default smart config avoids it when paged state enables resident weights. The model-neutral primitive remains dormant/reusable across backends: CUDA `OwnedCudaEvent` and HIP `OwnedHipTransferRetirement` implement `RetirementMark`, with zero-cost CUDA/HIP ring aliases over the shared `TransferRetirementRing`. Shared completed-root reuse, allocation-free common-frontier reconciliation, exact partial-tail paged COW ownership and canonical physical allocation+range identity are active; CUDA-forward prepared sets, streamed-head transfer binding and production HIP resident-text workspace/root binding use canonical ledger identity. Remaining work is additional real identity consumers plus cache-aware direct/async IO and broader authenticated streaming tiers — [details](memory-and-streaming/TODO.md)
```
Line 720
```markdown
- [~] P1 cpu-gpu-optimization — @pvl — forward kernel/transport checks pass; exact whole-model parity before measured tuning and the matched benchmark campaign — [details](cpu-gpu-optimization/TODO.md)
```
Line 721
```markdown
- [~] P1 pipeline-composition — @pvl — recursive primitives/pipelines/profiles; shared execution adapters active, reuse current adapters in Fabric; Qwen expansion deferred — [details](pipeline-composition/TODO.md)
```
Line 722
```markdown
- [~] P1 cli-device-routing — @pvl — unified run/config/source/device selection; preserve behavior through Fabric SDK/CLI migration — [details](cli-device-routing/TODO.md)
```
Line 723
```markdown
- [~] P2 model-execution — @pvl — current Qwen CUDA forward owns source-real fused 2/4/8-row contiguous+paged transport, complete-domain prefix reuse, event-backed/multi-flight primitives, retained stateless + multi-token attention/GDN prefill, reduced 4/8-row GDN layout selection and bounded paired-page KV gather with fused inactive-tail fill. Latest matched opt1 short-wave is135.236 tok/s contiguous/132.949 paged (~1.7% wall-time gap); current68-token refill is169.837/160.919 tok/s. Rejected A/B mechanics are retained dormant rather than deleted: lane regroup, copy+tail-zero,17 BF16 GEMM strategies (including restored terms64 shared-row, paired-boundary and K64 weight-cache variants), recurrent tiled transpose and GDN occupancy variants, with zero production consumers. The restoration sweep also repairs default/qualification/CUDA-native test cfg drift; the largest native-qualification lane is external-SIGKILL incomplete. Public graph serving deliberately remains Native. Large same-contract CUDA numerical acceptance still depends on approved references; populated small HIP and resident27B work remain separate. X2 is shared: preserve other owners and verify only ZeroGravity's incremental resource delta retires — [details](model-execution/TODO.md)
```
Line 724
```markdown
- [~] P2 model-acquisition — @pvl — [details](model-acquisition/TODO.md)
```
Line 728
```markdown
- [ ] programmable-service — @pvl — proposed design only: reusable service/SDK, native MCP, live revisions and recorded experiments; implementation not promoted — [design](programmable-service/README.md)
```
Line 729
```markdown
- [ ] multimodal — [details](multimodal/TODO.md)
```
Line 730
```markdown
- [ ] distributed-execution — [details](distributed-execution/TODO.md)
```
Line 731
```markdown
- [ ] platform-and-release — [details](platform-and-release/TODO.md)
```

#### [.agents/plans/cli-device-routing/TODO.md](../../../plans/cli-device-routing/TODO.md)

Line 576
```markdown
- [ ] D remaining package qualification: realize pinned native
  package and exercise ordinary packaged startup/physical load.
  Missing CUDA12.9/ROCm7.2.3 and build closure (3457 derivations in
  offline plan); no lock changes or implicit acquisitions.
  Complete assembled gate and return to measured P3D.
```
Line 584
```markdown
- [ ] Optional deeper exact per-request/phase and individual layer
  observations; keep profiling explicit and capability-bound.
```
Line 586
```markdown
- [ ] Optional terminal background helper only with dependency/offline
  approval; conservative Auto fallback must remain truthful. No additional
  theme catalog or persistent layout store now.
```
Line 590
```markdown
- [ ] Broader catalog presets, conversation history, dedicated graph
  visualization and unsupported routes remain explicit future scope.
  Existing direct text/JSON structural inspection is accepted.
```
Line 593
```markdown
- [ ] Extend advanced direct provider forced interactive/JSONL presentation
  and aggregate component download control without changing independently
  published receipts; existing direct provider progress and legacy sequential
  component executor remain valid. No general concurrent download scheduler,
  persistent event history or automatic partial deletion introduced.
```
Line 603
```markdown
- [~] Shared pre-Client transactional admission: accepted `f4746c23` adopts
  the original envelope before HIP source Client/runtime bootstrap; actual
  Qwen refusal/retry passes without leaked reservation or fencing.
  9ae6dd1e/e06213a5 now share exact context-free CUDA PCI and original
  configured provider reservation before Client on ordinary/pinned Linux
  CUDA routes, actual identity adoption and original live downward clamp
  with unused cold credit released. Real Qwen HF peer refusal (no new
  observed compute owner)/retry, pinned live fit and retirement, HF C1,
  GGUF pipeline/selective unload and HIP V2 C1/C8 pass. Existing Vulkan
  diagnostic attachment compiles. Logical pre-admission is conservative;
  current free memory still observed on actor after bootstrap when
  necessary. cbd2c119/197c2e26 add original shared host-backing constraint,
  immutable scoped caps, latest visible cgroup-v2 hard constraint, shared
  cold fit and real HIP local VRAM/driver intersection (no host/GTT sum).
  Original host lifetime upper remains logical; check actual next cold
  allocations. a6548863 extends original preadmission to ordinary Linux HIP
  and guarded native HIP; guarded exact-adapter Vulkan intersects local VRAM
  total/current use before original registration. Equal declared physical
  roles return no inter-domain transfer; distinct domains explicitly refuse.
  3b5a520d/fc38db03/e1decff5 close bounded explicit named Linux Vulkan
  registry reuse and physical admission: actual peer refusal/raced/warm
  reuse, independent envelope retirement and portable healthy/unknown.
  14bbbd48/5d952364/5a7535e7 qualify actual coherent mapped Vulkan
  producer on the original range and charge. No implicit zero-copy from
  colocated placement. Non-Linux, general host-visible GPU backing
  aliasing and OS hard-memory guarantees remain open.
  Minimum shared foundation exit review in the full plan; shared CLI
  presentation (UX-1) now accepted above, preserving the original runtime/selector.
```
Line 634
```markdown
- [ ] Recheck live source, ownership and accepted model/backend evidence before
  implementation; preserve root README, other plans and active implementation.
```
Line 639
```markdown
- [ ] Accept local paths, catalog/model names, `hf:`, `gh:`, `http:` and `https:`
  through one shared source selector and the existing acquisition/cache identity
  contracts. Recognized source schemes take precedence over local YAML suffix
  classification; only a local `.yaml`/`.yml` selector implies a run document.
```
Line 643
```markdown
- [ ] Resolve already acquired immutable exact sources, reject ambiguous variants
  and preserve explicit acquisition guidance when absent. URI parsing/resolution
  is not inference qualification. Reuse provider parsing/source identity rather
  than a second downloader or format-specific run loop; dry-run stays read-only.
```
Line 647
```markdown
- [ ] Every new CLI semantic option has a typed v2 field. Unit1 implementation
  and tests precede ROOT guarded fresh-mtime merge; final assembled gate remains
  required. Future split/NPU/remote units retain separate qualification.
```
Line 657
```markdown
- [ ] Normalize `run`, backend aliases and common task flags into one library
  request; preserve compatible existing invocations and actionable diagnostics.
```
Line 659
```markdown
- [ ] Extend the canonical pipeline document/compiler to proposed v2 with one
  model table, explicit model/pipeline entrypoint and typed run policy/task/
  diagnostics; do not introduce a separate config interpreter or runtime.
```
Line 662
```markdown
- [ ] Implement unambiguous positional model/config and explicit selectors;
  selector-free run loads only absolute-XDG/HOME `abird/zerogravity/config.yaml`.
  Missing/unreadable/invalid config fails without fallback or initialization.
```
Line 665
```markdown
- [ ] Implement CLI > selected config > built-in resolution with per-field
  provenance, origin-correct paths, whole-list replacement and explicit boolean/
  zero/empty semantics. Preserve alias equivalence and final constraint checks.
```
Line 668
```markdown
- [ ] Migrate model metadata to `--model-config`; cover every existing task,
  tokenizer, teacher-ID, prefill and audit option with typed config equivalents.
```
Line 670
```markdown
- [ ] Retain bounded strict YAML/graph validation; check the complete merged
  document before effects. Declared routes remain inert under run; graph and
  recursive execution still need their independently qualified implementation.
```
Line 673
```markdown
- [ ] Resolve exact local source and bounded task/model requirements through
  existing adapters; catalog/metadata status grants no executable capability.
```
Line 675
```markdown
- [ ] Add read-only inventory and stable physical identity resolution; derive
  actual vendor/backend support and deduplicate cross-backend aliases.
```
Line 677
```markdown
- [ ] Implement strict ordered allowlists, CPU-terminal semantics, local-only
  auto and all-neural-stage forced-backend checks before preparation.
```
Line 679
```markdown
- [ ] Implement current-memory observation with explicit provenance/age/unknown
  status, OS/cgroup constraints and host/UMA domain relationships. Do not reuse
  `max_memory` as free memory or mutate established operator ceilings.
```
Line 682
```markdown
- [ ] Resolve a safe default operator-ceiling/bootstrap policy once for a new
  process before context effects, so bare `run` needs no manual resource caps;
  preserve established domains and benchmark/serving controls.
```
Line 685
```markdown
- [ ] Integrate complete cold/prefill/decode/native/compiler/state/output costs
  with original ledger snapshots and authentic existing backing/reuse. Close or
  expose pre-admission context-bootstrap gaps; unknown costs cannot claim fit.
```
Line 688
```markdown
- [ ] Implement configurable headroom, all-GPU full-fit scan and qualified CPU
  fallback; explain missing split support when a model would otherwise spill.
```
Line 690
```markdown
- [ ] Revalidate and admit through original owners; bound safe startup replanning,
  preserve unknown-work fences and retain all submitted owners.
```
Line 692
```markdown
- [ ] Provide `devices list`, `--dry-run`, `--explain` and structured refusals
  without hidden execution/network/cache mutation during diagnostics.
```
Line 694
```markdown
- [ ] Validate the assembled unit on approved source/hardware/backend tuples;
  document actual supported tuples and unavailable current-resource probes.
```
Line 704
```markdown
- [ ] Define source-specific indivisible groups and embedding/head/shared-weight/
  MTP ownership; produce one complete feasible placement before any preparation.
```
Line 706
```markdown
- [ ] Extend original arbiter with all-or-none multi-domain admission if needed;
  collapse aliases and UMA domains, preserve prepaid-envelope/sublease rules.
```
Line 708
```markdown
- [ ] Integrate original state shards, typed activations and actual event/reader
  transfers into the existing prepared physical plan and fair workers; join all
  Ready events before the original SessionAuthority publishes one logical root.
```
Line 711
```markdown
- [ ] Prove same-backend multi-GPU and GPU↔CPU compositions separately before
  enabling each; qualify mixed CUDA/ROCm/Vulkan only with its own evidence.
```
Line 713
```markdown
- [ ] Verify full-logit/complete-state following-token parity, cancellation,
  partial preparation, transfer failure, unknown work and complete retirement.
```
Line 715
```markdown
- [ ] Compare full CPU and each feasible single/split route with complete cold/
  warm request costs; show capacity enabling separately from speedup.
```
Line 722
```markdown
- [ ] Introduce semantic stage-role constraints without model-family CLI routing
  branches; preserve full-run forced-backend policy and common allowlist.
```
Line 724
```markdown
- [ ] Qualify actual trained draft/MTP source and recursive state semantics;
  distinguish native MTP depth from supported proposal length.
```
Line 726
```markdown
- [ ] Add an NPU provider only through existing region/state/lifetime boundaries;
  prove end-to-end benefit versus available GPU draft and no-speculation routes,
  including transfer/verification/rejection/shared-domain costs.
```
Line 729
```markdown
- [ ] Resolve explicitly enrolled peer aliases to authenticated identities and
  capability/topology epochs; standalone auto performs no remote discovery.
```
Line 731
```markdown
- [ ] Coordinate bounded all-or-none holds through original per-host ledgers;
  implement authenticated transfers and exact state shard publication/fencing.
```
Line 733
```markdown
- [ ] Qualify first two-host contiguous layer/local-state composition on approved
  sources/hosts; report directional network/copy/crypto/queue costs and loss.
```
Line 735
```markdown
- [ ] Keep remote inference APIs that hide region/state contracts outside native
  device routing; no SSH/shell or implicit artifact downloads for placement.
```
Line 744
```markdown
- [ ] **Syntax equivalence:** canonical/alias/repeated flags normalize identically;
  conflicting backend, mixed `auto`, empty device, unknown host/ID and CPU before
  GPU refuse. Unsupported backend is reported without model preparation.
```
Line 747
```markdown
- [ ] **Default config:** present/missing/unreadable/invalid default; absolute,
  relative and unset XDG base; valid/absent HOME fallback; no cwd/parent search.
  Explicit model/config/graph skips default overlay; help/version do not load it.
```
Line 750
```markdown
- [ ] **Config discrimination:** YAML suffix, extensionless explicit --config,
  --model, odd model filename, malformed/unsupported schema, multiple positional
  selectors and old model-JSON --config produce the specified result; no model/
  config fallback, automatic pull, initialization or side effects.
```
Line 754
```markdown
- [ ] **Config/CLI parity:** direct YAML and flags yield equal typed requests;
  graph YAML and declarations share one instance table/compiler. Source metadata,
  tokenizer, prompt/context/output/raw/teacher/prefill/audit/numerical/speculation/
  role/device/diagnostic fields and semantic validation round-trip equally.
```
Line 758
```markdown
- [ ] **Precedence/provenance:** CLI scalar wins, alias equals canonical backend,
  default only fills absent values; false/zero/empty/auto are preserved and
  validated. Repeated CLI devices replace config list as a whole; graph list
  replacement/clear detects dangling references and duplicate IDs.
```
Line 762
```markdown
- [ ] **Path bases:** config-origin source/sidecar/audit paths use selected config
  directory; CLI replacements use invocation cwd. Moving cwd, config symlinks and
  same relative spelling with different origins cannot silently retarget fields.
```
Line 765
```markdown
- [ ] **Config safety/entrypoint:** unknown/duplicate fields, expansion/depth/file
  limits, custom tags/includes/interpolation, missing/ambiguous entrypoint,
  contradictory final backend/device policy and legacy model-config spelling
  refuse before execution. Selected graph runs once; declared routes do not bind.
```
Line 769
```markdown
- [ ] **Identity:** CUDA/Vulkan aliases of one card count once; AMD discrete and
  NVIDIA integrated classifications cannot invert vendor routing. Snapshot
  indices never survive reorder/restart without physical revalidation.
```
Line 772
```markdown
- [ ] **Forced scope:** CUDA+AMD rejects before allocation/compiler activity;
  forced GPU+CPU spill or incompatible NPU draft rejects; forced CPU runs every
  requested neural stage on CPU or refuses a missing capability.
```
Line 775
```markdown
- [ ] **Full fit:** both vendors fit→NVIDIA; NVIDIA insufficient/occupied and AMD
  fits→AMD; later listed GPU full fit precedes first-card split; GPU-only explicit
  list cannot reach CPU. NVIDIA unavailable/fenced is a precise exclusion.
```
Line 778
```markdown
- [ ] **CPU fallback:** no GPUs, missing GPU build, unqualified GPU model and no
  qualified split each reach CPU only if allowed, qualified and currently fitting.
  An unqualified model everywhere gives no invented inference route.
```
Line 781
```markdown
- [ ] **Current pressure:** large total VRAM with low free bytes does not fit;
  cross-process occupancy, OS/cgroup pressure, missing/stale counters and
  fragmentation produce conservative proposals and bounded allocation failures.
```
Line 784
```markdown
- [ ] **Accounting:** original leases plus actual backing plus unbacked promises;
  prepaid envelope and native partition; idle retained pools; authentic reuse;
  unknown/captured readers. No duplicate charge/free credit or cap enlargement.
```
Line 787
```markdown
- [ ] **UMA:** CPU/GPU/NPU alias one memory domain; cross-device views/transfers
  retain proper fences and charge physical backing once. Headroom applied once.
```
Line 789
```markdown
- [ ] **Complete peaks:** weights fit but prefill/KV/output/compiler/native/capture/
  draft costs do not; reject. Disjoint phase maxima are not blindly added; actual
  overlapped lifetimes, COW, transfer and old/new state are not omitted.
```
Line 792
```markdown
- [ ] **Headroom:** percentage/bytes/default/floor/overflow validation; resolved
  amount shown; reducing margin never raises a physical/operator ceiling or
  waives source/shape/native qualification. Bare-run bootstrap records a safe
  default once; later live-free changes never resize the registered ceiling.
```
Line 796
```markdown
- [ ] **TOCTOU:** external allocation and concurrent internal admission between
  proposal/admission/preparation; all-or-none holds and known-safe rollback;
  at most one fresh replan. Dry-run and cached plan never grant reservation.
```
Line 799
```markdown
- [ ] **Unsafe preparation/flight:** unknown module load/unload, transfer/capture/
  launch retains/fences original owners; no alternate-backend replay, partial
  root/output publication or reuse based on cancellation/timeout alone.
```
Line 802
```markdown
- [ ] **Split feasibility:** largest legal prefix leaves a feasible remainder;
  indivisible tail/tied embedding/head cases; GPU→GPU→CPU exact state and
  activation transfer. Unqualified mixed numerics refuse rather than retag.
```
Line 805
```markdown
- [ ] **Runtime equivalence:** real full affected logits/tensors, every required
  state domain, natural following-token continuation and task outputs match the
  selected numerical contract for each admitted source/profile/composition.
```
Line 808
```markdown
- [ ] **Fairness/lifetime:** overlapping requests/models preserve independent
  roots, original fair progress and complete reader retirement under pressure;
  successful cleanup cannot hide an earlier semantic failure.
```
Line 811
```markdown
- [ ] **Diagnostics:** list/dry-run leave model, GPU context/compiler, resource
  ledger, cache and network unchanged; report unknown rather than probe by
  execution. Explain identifies each rejection and final route without corrupting
  output or exposing prompts/secrets.
```
Line 815
```markdown
- [ ] **NPU role, future:** qualified NPU still loses when transfer/verification/
  rejection/queue costs dominate; wins only with applicable full-request benefit.
  Stale evidence rejects automatic speed claim; default auto selects ordinary
  decode without proven benefit, optional draft-device does not force drafting,
  and required MTP/draft/source features are not omitted.
```
Line 820
```markdown
- [ ] **Remote, future:** unknown enrollment, identity/epoch mismatch, denied
  source/data grant, partial holds, slow/relayed link, late Ready, lost ACK and
  uncertain DMA preserve original authority/leases; no implied discovery or HA.
```
Line 823
```markdown
- [ ] **Performance:** authorized paired whole-request comparisons, cold/hot
  preparation, TTFT/ITL and total latency, memory/IO/transfers and fair load;
  compare against CPU/single-GPU baseline and include slower-split negative cases.
```
Line 826
```markdown
- [ ] **Final assembled gate:** after applicable unit qualification, run
  `CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py -- bash scripts/check.sh`.
  This design-only draft does not run the gate or any GPU/model tests.
```

#### [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../../../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)

Line 153
```markdown
- [ ] UX-P-M2 optional richer request and phase inspection beyond the presentation refinement:
  exact current response/request identity, per-request run progress,
  prompt/prefill/queue and decode timings where original boundaries
  provide them; optional bounded recent request samples/latency
  distribution only if justified, no unbounded history. Detailed
  layer/device topology across actual adapters including future mixed
  placement, layer roles/types from original model geometry, reported
  memory by owner class. Per-layer time is explicitly profiled, never
  estimated from model TPS or enabled via per-layer GPU synchronization
  by default. Reuse authoritative provider completion/timing contracts;
  qualify observer overhead and physical execution on relevant hardware.
  Keep unreported observations explicit. No requirement to invent
  unsupported split/offload or per-layer telemetry to fill a dashboard.
```

#### [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../../../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)

Line 770
```markdown
- [ ] **UX-P4 — finish ergonomics and acceptance:** Unicode wrapping/caret,
  scrollbar/follow/selection edge cases, small viewports, accessibility,
  focus order, no-color/ANSI, busy/disabled/stale/error/empty states,
  cross-client theme revision, browser retirement and terminal cleanup.
  Real cached resident inference/serve/download/config simultaneous
  regression through mouse and keyboard, full offline isolated gate,
  updated CLI guide/help and owner handoff. No physical GPU perf claim.
```

#### [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../../../plans/cpu-gpu-optimization/BACKEND_PARITY.md)

Line 108
```markdown
- [ ] Portable arithmetic assembled integration: existing recorded typed embedding→ordinaryRMS→
  projection slice, same ResidentProgram traversal/service/flight, explicit
  TorchCpuBf16Avx2MixedSourceV1 contract. Reuse the existing64lane projection
  shader; preserve every RMS materialization/reduction and check actual bits.
  B1/H1024or2048/W<=32MiB, provider64MiB/physical256MiB/host128MiB diagnostic
  bounds; no model/state-root/serving grant. CUDA SM86 rsqrt/native profiles
  remain separately unavailable. ROOT reviewed runtime/reference source;
  strictHIP/Vulkan/CUDA and focused guards pass. Both authentic pinned public
  HF/Torch captures plus independent validators pass all11 boundaries. Actual
  ten-process HIP/Vulkan cohort now PASS: both healthy H1024/H2048 exact public
  boundaries plus private CPU stages/packed RMS/FP32 projection,3nodes/28
  dispatches/17readbacks/callback1/finalresident-event-physical0. RMS/projection
  unknown cuts on each provider and both shared-PCI directions retain actual
  source/234664B/pending1/unpromoted outputs/64or128MiB envelopes;0D2H/Ready/
  callback. ROOT independently reproduced exact collector/outcome/source/
  binary/reference/cap/test/group/reap/EOF checks; finaljobsnone/VRAMbaseline
  observed, notpeak. Reviewed21paths merged MAIN with freshmtimes/backups;
  ISO held for CUDA diagnostic. Next combined fullgate remains pending.
  Finite synthetic3node CPU-profile proof only; no broad32MiBgeometry, learned
  model, CUDA-specific profile, serving or performance grant. Full model parity
  needs its actual backend/reference contract, not a provider retag.
  Actual arithmetic results.
```
Line 130
```markdown
- [ ] Whole-model HF and serving profiles on each backend, with full vocabulary,
  every state domain, private natural feedback and independent concurrent roots.
  Gemma E2B whole35 bridge design
  maps direct gamma1536/grouped256/512, actual call-M/PV contraction, source
  row/full-K tiles and numeric-zero-tie262144 greedy into the original engine.
  Reviewed13path source/call/observation/tile contract checkpoint merged MAIN;
  core183/Gemma32/Qwen79/strictClippy/fmt pass. Original whole35 traversal,
  authentic gamma/unit-V roles, callM/projection/PV geometry and <=1MiB frame
  recipes preserve old profiles. Inventory prices one4MiB call; every other
  simultaneous call/frame/native owner still needs actual admission. Lowerers
  and full model/state/physical qualification continue in isolated checkouts
  from current MAIN+portable21. No second traversal/IR or monolithic fit grant.
```
Line 142
```markdown
- [ ] Before any large Vulkan matrix consumer, use the device's effective buffer
  and storage-binding limits. CubeCL's Vulkan index64 path can expose heap size
  as max_page_size; that is not a single-binding limit. Existing actual
  transport<=3MiB and arithmetic<=32MiB callers have independent small bounds.
  Gemma E2B PLE table262144x8960 BF16=4697620480B exceeds x2's effective
  0xfffffffc buffer/0xffffffff storage-binding bounds; use authenticated
  selected-row reads or checked paging. No monolithic admission/fit claim.
```
Line 149
```markdown
- [ ] Product execution/declarative packaging must use a mutually compatible
  host-libc/compiler/backend SDK closure. Preserve the actual per-job loader
  requirement in qualification; successful prefixed tests do not qualify a
  differently launched run-rocm/serving binary. Avoid global environment repair
  or repository-external configuration changes without applicable authorization.
```
Line 154
```markdown
- [ ] Matched performance after correctness. Existing owner order remains
  .8BC1+C4 superior → C8 superior →2B; Qwen27B/Gemma integrate independently,
  with their GPU qualification/benchmarks on pvl-x2 HIP. No timing promotion
  from compilation, missing reference runtime or an unmatched source/codec.
```

#### [.agents/plans/cpu-gpu-optimization/TODO.md](../../../plans/cpu-gpu-optimization/TODO.md)

Line 66
```markdown
- [ ] Fresh paired 27B C1. No historical ratio as acceptance.
```
Line 67
```markdown
- [ ] Complete assembled gate remainder. P3C gate 1785/0/97 across
  237 completed suites, 1200s timeout during serving-only rebuild;
  strict production lint and physical region qualification passed.
  Resume remaining checks; no repeated physical A/B required.
```
Line 82
```markdown
- [ ] Measure and close remaining native costs, including temporal/GDN
  and attention regions, ragged/stateful
  cohort work, paged/prefix reuse and sustained refill. Reuse existing
  shared primitives and original state owners; do not promote by
  compile-only or narrow timing. No separate GPU engine.
```
Line 91
```markdown
- [ ] After correctness: optimize CUDA `.8B`/`2B` on l5 and ROCm `.8B`/`2B`/`27B`
  on x2 across fitted active contexts and C1/C4/C8/C16/C32/C64. High concurrency
  belongs on sufficiently capable hardware; preserve actual active/queued widths.
```
Line 94
```markdown
- [ ] Beat the matched, pinned vLLM baseline in every required feasible run;
  diagnose losses, retain all samples and separate throughput/latency metrics.
  Prefer simple shared-layer fixes and measured hot-path changes. Finite source
  diagnostics and old timings are not current ordinary-serving performance.
```
Line 98
```markdown
- [ ] x2 compute/memory/storage use is authorized without routine requests;
  do not relax numerical/source/ownership contracts to obtain a timing win.
```
Line 116
```markdown
- [ ] Run current-source `.8B`/`2B` model, cached, fault, shutdown and fitted-context
  qualification plus final full gate. `.8B` native/reference inputs were recovered
  offline on 29 Oct and fresh phase-1 capture passes with the existing 8 GiB
  reference host profile. Ordinary cuBLAS initialization now refuses a private
  driver export-table call before model math; preserve allocator ownership.
```
Line 121
```markdown
- [ ] Run the one serial campaign specified in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. Preserve the
  historical `2B` C16 loss and all cap/resource asymmetries; no new benchmark
  was executed in this checkpoint.
```
Line 128
```markdown
- [~] [Shared vLLM/llama.cpp correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md)
  across all models; .8B initial/cached47–50, then genuine long contexts and
  CPU/CUDA/ROCm/Vulkan. All agents GPT-6.1 Sol xhigh. Earlier B4/C16/27B order
  below is historical; no new performance or27B capture before correctness.
```
Line 132
```markdown
- [ ] Preserve case5 FAIL101 and quarantine. Original default vLLM N1/B4 also
  has the same six QKVZ BF16 differences at frontier47 with identical inputs,
  input RMS and48 prior planes. Width-specific original agreement and model
  accuracy are distinct; no arithmetic substitution or failed-run relabel.
```
Line 139
```markdown
- [ ] Current B4 → fresh optimized matched C16 (.8B +2B) → x2 original27B,
  latest owner order; no C2. Base `d0fff261`, all246 signatures verified;
  README unchanged. All current lanes: GPT-6.1 Sol xhigh, owner override.
  Owned run.
  Final evidence index.
```
Line 326
```markdown
- [~] User extends both-model sequence to C16, thenC32 andC64; NO C2. Implement
  genuine populations and honest active8/B4 observations. Latest user direction:
  resume all parallel tracks now. The78 signed logical commits are complete;
  C16 correction, Qwen27B, Gemma4, Vulkan, HIP and shared queue have independent
  Pi lanes. ROOT coordinates builds/physical ownership and quiet timings.
  Default pending count unlimited, optional configured cap, actual HOST
  admission unchanged. C32/C64 follow queue acceptance. C16 correction and
  grouped controls run separately from product source; old drafts preserved.
  Audit/store latest and best verified matching historical C1/C4/C8 plus new
  bands, with source/profile and stock arm from SAMEattempt, no cherry-picking.
```
Line 340
```markdown
- [~] C16 both executed on frozen21. Clean2B: ZG78.7859tok/s,1.62466s;
  vLLM95.9974tok/s,1.33337s. Each16offers/16completed/128tokens/0errors,
  original semantic/source/owner closure healthy, actual active8/B4 and compiler0.
  Rate refusal is a measured performance loss, not numerical/cleanup failure.
  First.8B timing overlaps audit scan; one repeat105.7331vs96.6544tok/s has an
  extra sampler and remains diagnostic, not quiet/best evidence. No third rerun.
  Scope review.
```
Line 566
```markdown
- [ ] Shared compiler lifetime/readiness: fix checked all-exit raw NVRTC cleanup,
  retain/fence uncertain destruction and partial module loads; establish actual
  context-lifetime host/device ownership before eager exact-recipe preparation.
  No global DryRun, dummy roots or unpriced cache. Existing model-local128MiB
  loader is host scratch, not a persistent CUDA context charge. Numeric ceilings/
  complete fit remain unresolved; Sol HIGH implements the contained foundation.
  Astra architecture.
```
Line 573
```markdown
- [ ] After current C8/refill and source113 qualification: shared prepared matrix/
  compact IO reuse, temporal work, optimized eligible GEMM/attention/GDN, pages/
  full-domain prefix/COW, admitted prefetch and graph replay. Preserve numerical
  profiles; source113 CPU-order dot is not TensorCore/BLAS parity. Family and new
  model gaps are queued in model-execution; no hardware eligibility by name.
```
Line 710
```markdown
- [ ] **Parallel implementation, third merge — genuine BF16/HF request batching
  (owner directive,23Oct).** Develop the physical multi-request unit now; merge
  after current storage/residency/architecture fixes, before further N1 microtuning.
  Start with genuine canonical47 B4/B8 initial prefill (188/376 total tokens)
  through SAME independent roots into decode and correct partial-batch fallback;
  extend mixed frontiers through shared engine
  cohort/binding/workspace APIs. Reuse existing root-cohort publication, but
  implement compatible BF16 attention/GDN/projection lowering rather than
  enabling the older GGUF/F32 path. Preserve independent row states, natural
  feedback, fair work, cancellation/quarantine and current resource caps.
  Validate row permutations/full logits/all states and physical/API behavior,
  then matched C1/C4/C8; preserve the C1 fast path. Request batching is distinct
  from operation fusion; no speedup or superiority claim before measurement.
```
Line 723
```markdown
- [ ] Lift reusable source identity, bounded immutable reads, prepared bindings,
  actual-flight indices and resident matrix transport into shared components.
  Select qualified implementations using complete host/device live costs;
  a family adapter may restrict mathematics without duplicating common policy.
```
Line 727
```markdown
- [ ] Shared resident-backing pool + immutable layout/access metadata + bounded
  transfer/frame retirement, from23Oct parallel source audits. Keep existing
  model traversal/publication and current root/lease freshness; price live,
  idle and unknown owners until actual retirement. Expose minimal common APIs
  through existing prepare/bind/submission/completion objects. CUDA/HIP pinned
  staging and Vulkan queue/mapping need their own physical proof; no inferred
  speedup or zero-copy claim. Follow the coherent units in the linked design.
```
Line 734
```markdown
- [ ] Demonstrate superior matched .8B C1 AND C4, then run C8. Only after all
  three wins, optimize/benchmark2B. Keep original quality/source/caps and report
  single-pass uncertainty. Latest prepared-binding release1 observes C1+78.62%/
  C4+26.67%/C8−1.09%; C8 superiority remains open.2B head residency is fixed;
  actual physical/API pass and C1+15.32% with the explicit4608MiB profile.
  Genuine batching precedes wider fresh timing bands; stable superiority is unproved.
```
Line 740
```markdown
- [ ] Merge Qwen27B/Gemma contained units as ready in parallel. Their later GPU
  qualification/benchmarks use pvl-x2's AMD gfx1151 through ROCm/HIP.
```
Line 742
```markdown
- [ ] Bring Vulkan implementations to CUDA parity independently; AMD uses HIP,
  not an implicit Vulkan/CPU substitute. Preserve one engine/physical service,
  independent roots, fair work and completion/quarantine through each provider.
  Read-only pvl-x2 inventory confirms96GiB GPU memory, existing ROCm7.2.4 and
  RADV/Vulkan. Availability/compilation is not numerical or performance parity.
  [Shared components and backend implementation units](BACKEND_PARITY.md).
```
Line 749
```markdown
- [ ] **OPT-01 matched short baseline:** after parity, established same-source
  C1/C2/C4/C8 profiles, original ABBA+BAAB/offered-load controls, real TTFT/true
  token ITL/E2E tails, correct committed/delivered SLO-goodput and failures.
  Separate unprofiled timing from CPU/driver/kernel/copy/IO diagnostics; pin
  actual binary/profile/caps/EOS rather than retagging old GGUF workloads.
  Quick .8B canonical wave8 C1/C4 baseline completed: ZG0.9557/0.9511 output
  tok/s vsstock38.5021/49.6408. Owner23Oct now requires fixing the gap and
  beating vLLM first;2B/full repeated/ragged timing deferred. C8 pair6 is now
  completed above; earlier C8 cancellation is superseded. Preliminary
  single-pass result, no repeated-run confidence or stable-tail claim.
```
Line 759
```markdown
- [ ] **OPT-02 reusable bindings:** profile then qualify stable leased row/
  workspace metadata, bounded diff uploads, compact device feedback and removal
  of redundant source/state/readout copies in the original actor. Source/root/
  epoch/physical generations and unknown-completion ownership stay authoritative.
  After the current short baseline, measure the1MiB streamed vocabulary head's
  actual source reads/copies/launches. Qualify admitted larger windows or full
  residency where the complete model/root/workspace inventory fits; retain
  streaming when it does not. Investigate sharing serial cold-geometry storage
  by genuine liveness/alias proofs rather than summing six separate cohorts.
  Both are performance hypotheses, not measured gains or permission to raise caps.
  Current source uses485/970 authenticated1MiB reads+H2D+kernel+same-stream
  checkpoints per .8B/2B Head. Existing .8B original full-table selected-head
  actor offers a reuse path. Raw508,559,360B .8B table addition stays below the
  present4GiB provider/host upper bounds, before deriving new exact overheads;
  original estimate is now superseded by actual .8B validation below. 2B cannot
  inherit that fit claim; evaluate larger tiles and proved workspace reuse.
  Active isolated resident-head unit reuses original full-table actor, keeps
  same arithmetic/source/private ownership and actual4GiB/5GiB caps. Separate
  warmed-process CPU profile now closed healthy: sampled user CPU cycles57.573%
  SHA256,15.202% BF16 finite scanning,10.195% actor spin,7.341% memcmp. Private
  stripped addresses classified from actual instructions. These are CPU cycle
  fractions, not wall/GPU percentages; perf-stat file was empty. Static30.31GiB/
  31,040sync per64forwards is not a measured time percentage.
  Assembled resident .8B passes actual40 natural calls/all5 prompt lengths with
  exact boundaries/fullV/all-state/feedback and pressure/stale/precancel/retirement.
  Actual resident head508,559,360B; source-derived provider upper2,625,406,976B/
  host upper3,397,702,556B fit unchanged4GiB limits. Conv/recurrent/lastFA fault
  cases pass; head-unknown exposed verifier's old streamed-only error recognizer.
  Exactly2 resident strings added behind unchanged error/index254/fault20|21/
  actual-enqueue gates; two affected Head faults await rebuilt fixture. Vendor117
  CPU guards pass. No speedup or complete new-batch acceptance claim yet.
  Follow-up physical Headunknown+cancel PASS; matrix40+all5faults complete.
  Quiet resident CLI2 diagnostic8requests/64forwards exact, owned source/retirement
  closed: forward6.907854s, bind_program3.629112s, enqueue3.021396s,
  complete/readback0.148894s. Nested Head0.005158s,0H2D/0checkpoints/1native per
  call; prepare includes forward, so totals must not be added. Instrumented
  wave7.115s is not an unprofiled performance win. Next substantial host unit
  addresses reusable cold construction and attempt-local state proofs while
  preserving dynamic root/session/generation/fence/cancel/ownership checks.
```
Line 798
```markdown
- [ ] **OPT-03 prepared optimized regions:** close existing production graph
  admission in the serving plan; qualify exact producer/consumer fusion,
  prologue/epilogue layouts, finite decode/prefill/verify shape variants and
  source-derived packs. Preserve materialized casts/reductions, aliases and
  effective fused read lifetimes. Fewer graph submissions are not fewer kernels.
```
Line 803
```markdown
- [ ] **OPT-04 temporal/fair work:** extend existing native sequence batches
  with actual multi-token dense/GDN prefill and fair mixed-work chunks; retain
  independent state and profile-specific arithmetic. Serving owns scheduling
  integration; memory owns pages/prefix/COW. Re-run short concurrent baselines
  after singles and meaningful combinations before larger contexts.
```
Line 808
```markdown
- [ ] **OPT-05 state/residency composition:** full-domain compatible prefix
  intersection, pages/COW, exact source chunk/pack sharing, safe scratch reuse
  and bounded transfer readiness through existing owners. Benchmark cache hits,
  cold arrivals, long prefill versus decode, memory displacement and fair tails.
```
Line 812
```markdown
- [ ] **OPT-06 larger dense source:** after long-context prerequisites, original
  27B execution using authenticated layer/row windows, coalescing/batch reuse
  and admitted prefetch. Price every required dense matrix plus activation IO;
  a sparse expert cache cannot turn this checkpoint into a sparse model.
```
Line 816
```markdown
- [ ] **OPT-07 optional proposals:** target verifier/all-prefix rollback first,
  then bounded n-gram/Recall/suffix and compatible trained MTP/block drafters.
  Joint finite cost policy considers batch/graph/depth/IO/retained state and
  selects K=0 when it loses. Exact distribution, seeded trace, numeric profile
  and quality changes are distinct gates. No acquisition/training implied.
```
Line 821
```markdown
- [ ] **OPT-08 nested profiles:** reconcile primitives→recursive pipelines→
  profiles with the pipeline-composition plan. Compile/in-line/specialize closed
  regions through the original engine; no per-token interpreter/search, new
  serialized IR, model loop, allocator or publisher. Structural design can
  proceed in parallel; new framework implementation must not delay parity.
```
Line 826
```markdown
- [ ] **OPT-09 deferred capabilities:** typed sparse selection, grouped experts/
  protected SLRU/hotsets/replicas, deterministic PLE/Engram IO, source-dependent
  shared-KV/liveness, hardware-specific MMA/PDL and derived weight/state codecs.
  Activate only for qualified Qwen/Gemma variants, then other model/device work.
```
Line 830
```markdown
- [ ] **OPT-10 promotion:** source/full-logit/all-state/natural-output, actual
  cancel/pressure/unknown-completion/fair serving and complete isolated check.sh;
  repeated complete-request benefit including cold/setup/memory/energy and
  negative cases. Do not multiply external gains or promise universal superiority.
```
Line 840
```markdown
- [ ] Qualify [cross-stage residency/fusion](../pipeline-composition/REGIONS_AND_PROFILES.md#resident-values-and-cross-stage-lowering--owner21-oct)
  through the original engine after baseline: compare ordinary, resident-chain,
  graph and fused paths; retain intermediates/feedback on device where eligible,
  report actual H2D/D2H/device traffic, host waits and reasons for required
  bridges. Preserve arithmetic/declared approximation, original commits,
  lifetimes/cancel/fairness and measure complete-task benefit/negative cases.
```
Line 846
```markdown
- [ ] Complete the dedicated [ExLlamaV3 investigation](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md):
  pinned kernel/packing/transform/codec consumers, shape/model/backend limits,
  KV, batching/graphs, CPU offload and partition seams; exact file/dependency
  licenses and static C/Rust ABI versus direct-port disposition. Add independent
  fixtures and map mechanisms into existing plans; existing EXL3/QTIP calibration
  design is not missing and must not be duplicated. Initial scoping is not a
  completed audit or a new entry in the completed416-mechanism inventory.
```
Line 853
```markdown
- [ ] Implement native kernel-contract comparison/fixture support, reusing or
  directly porting suitable TensorFold harness/leaf code after license/ABI
  review. Add planted rounding/reduction/NaN/tail/no-write/alias/source defects
  and prove every expected rejection. Invalid hardware configurations refuse
  before launch. Keep broken controls test-only; independent oracles, actual
  model/all-state/physical checks and full isolated check.sh remain required.
```
Line 859
```markdown
- [ ] Implement the useful kernels/components identified by these investigations
  through existing providers, using static-native reuse first and faithful
  direct ports when unsuitable for linking. Qualify the implementation as well
  as the harness; an upstream passing test is not local runtime acceptance.
```
Line 863
```markdown
- [ ] Specialize first for the NVIDIA cards on both existing machines, then
  prioritize Strix Halo/gfx1151 ahead of all other new hardware and cluster
  work. Keep broad model/device/platform compatibility as the long-term target,
  with portable paths and actual per-target gates; retain the separate gfx90c
  hold. Hardware order does not alter parity→short→long→dense27B model order.
```
Line 869
```markdown
- [ ] Bench and hyper-optimize in strict user order:
  Qwen3.5 2B, dense Qwen3.8 27B including SSD/coalesced layer-window streaming;
  Gemma4 E2B/26B/31B; Qwen3.8 Flash-Next Q2/~3.5-bpw/Q4
  and MTP/drafter/n-gram pipeline. Optimize complete
  request goodput with the same model semantics, source quant
  calibration and StateRoot precision. Do not change the
  Renoir/gfx90c launch hold or assume measured superiority.
  Routed-expert streaming applies only to later source-defined MoE variants.
```
Line 878
```markdown
- [ ] Keep the local Renoir/gfx90c hold: 2B initialization aborted and automatic resets wedged it; no further launch/reset/recovery or Drop-retirement proof is implied.
```
Line 879
```markdown
- [ ] Establish controlled cold/warm request baselines across all five GPU/three CPU optimization targets; accepted five backend profiles do not mean five cards or fleet-wide maximal capability use.
```
Line 880
```markdown
- [ ] Qualify capability-selected AVX2/AVX512/VNNI quantized kernels, cache/thread/topology policies and source-derived repacking while preserving reduction/rounding/zero/subnormal rules.
```
Line 881
```markdown
- [ ] Measure native/Vulkan tiling, subgroup/vector loads, packing, source-exact fusion/prepared dispatch; gate tensor/MMA/WMMA/integer-dot use by exact arithmetic, not advertised support.
```
Line 882
```markdown
- [ ] Evaluate explicit NativeF32 projection policy only after physical FMA edge tests, all-codec trained vectors and whole-model/cancellation/replay gates; WideF64 stays default meanwhile.
```
Line 883
```markdown
- [ ] Profile then qualify captured graphs/replay, bounded device loops/persistent scheduling, CPU/GPU overlap and exact optional GPU tokenization/detokenization; prepared plans alone are not graph capture.
```
Line 884
```markdown
- [ ] Keep separate LLVM code-generation paths and broader accelerator backends unqualified until independently built and physically tested; accepted native paths use CPP NVRTC/HIPRTC.
```
Line 885
```markdown
- [ ] Qualify optional EXL3/QTIP/trellis/codebook/low-bit derived packs and calibration identity/quality separately from original source semantics. No hidden precision substitution or default steering.
```
Line 886
```markdown
- [ ] Promote only repeated complete-request gains with cold/warm cost, tails, memory, power, source correctness, negative results and qualified capability/version guards.
```
Line 888
```markdown
- [ ] Gate future compiler/driver/libm and fast-arithmetic profiles with scalar fingerprints, physical edge/stress and trained full-logit/state tests. WideF64 is qualified on measured inputs, not a universal IEEE FMA emulation.
```
Line 889
```markdown
- [ ] Qualify real deadline wakeups, concurrent/multi-stream scheduling and actual driver failure/recovery before broader worker claims; queue deadlines currently need scheduling/poll opportunities.
```
Line 890
```markdown
- [ ] Keep the local gfx90c hold. If a healthy/recovered profile is separately authorized, localize retained allocation/H2D/final-sync initialization before changing kernels; natural SIGABRT establishes neither Rust Drop quarantine nor reclaimed storage.
```
Line 891
```markdown
- [ ] Consider read-mostly publication only after representative contention and ownership evidence. If left-right fits, test deterministic dual replay without IO/RNG/admission/state/device effects, one writer, persistent non-Sync readers, short guards without await/load/device work and explicit publish/drain/shutdown. Account for both indexes/logs while sharing one payload; do not reopen the rejected cold-catalog migration.
```
Line 893
```markdown
- [ ] Resolve applicable SYK-011..016 source/derived-quality/LLVM/SLO/pressure/steering choices from the [specialization reference](../../research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md) before that slice; proposed SYK-002..010 are not frozen user approvals. Preserve negative candidates and the default disabled steering policy.
```
Line 910
```markdown
- [~] Shared queue checkpoint preserves application-owned HOST admission,
  unlimited default pending count and optional cap. Final batch corrects
  tokenizer construction, original Rayon reuse, HTTP framing/serialization
  and worker/last-reader ownership. HTTP handles and connection credit survive
  through join; original default thread stacks remain runtime-selected.
  Platform stacks/TLS/caches and OS/driver headroom remain separate, unquantified
  scope: application reservations are not process RSS or a full-process fit.
  Contract decision.
  CPU functional acceptance is complete; the final full CPU gate passed
  rc0 25Oct on the committed tree. Assembled GPU checks PASSED 25Oct
  (22/22 rc0: builds/stricts, cuda_compiler_context 4/4, loaded/inventory
  4/4, CLI baseline/serve-short_hf, host-profile umbrella, four ignored
  route cases alone, five actual source-cost cases) —
  execution.
  Physical device scopes (CLI direct route, serving) remain open.
```
Line 955
```markdown
- [~] Direct short-HF route lifetime correction: preliminary tokenizer drops
  before model loading, but its static retained-credit vector never releases.
  Return tokenizer plus its actual lease; validate the exact legitimate
  process-global bootstrap baseline through route/model closure. No VM9/H14
  source overlap. Closed11-path source draft has the typed owner; ROOT/Astra
  required collected corrections for request payload/credit lifetimes,
  unconditional original close, exact bootstrap/backend baselines and tests.
  Those source repairs landed in `52f76a0`; the affected optimized/strict
  batch and the final full CPU gate passed rc0 25Oct; real source-cost/
  lifetime and GPU serving/ownership checks remain pending.
```
Line 965
```markdown
- [~] CUDA B4 HOST requirement needs correction before fresh acceptance.
  Source-derived P16 lower bound4,341,525,623B already exceeds4GiB by46,558,327B
  before bootstrap/native/other metadata; old source21 HOST fits omit the new
  R+G+V credit. Cost-only inventory currently bypasses that owner too. Preserve
  all real charges, GPU caps and CPU4096MiB population controls; review honest
  configured HOST requirements versus real owner/phase savings. Explicit
  short-HF8192MiB policy landed in `52f76a0`; CPU/default4096 and legacy4GiB,
  provider/physical and H/G/V caps remain unchanged. Measured 25Oct
  (application-owned configured-domain accounting at 8192MiB, gpu_executed
  false, no process-RSS or device claim): N1 .8B host_upper 4,075,700,811B,
  N1 2B 4,111,001,099B, B4 2B 4,741,293,239B, B4 .8B 4,736,259,779B — all
  fit 8GiB; legacy 4GiB refusal tied to authenticated host cost (excess
  446,325,943B, provider within cap). Real RAM/cgroup availability and
  device/serving execution checks remain open.
```
Line 989
```markdown
- [~] Five-lane source is assembled in MAIN; the final affected batch completes
  portable core admission, actual spawn-capture ownership and direct-lease
  metadata. Original private-network HTTP checks now execute without a fallback.
  The final source freeze/full CPU gate passed rc0 25Oct and the five-lane
  batch landed as signed commits (`8f01635`..`68e13a8`); assembled GPU/
  physical checks, H6/G8/V10 cases and lane-tree retirement remain pending;
  no new benchmark yet.
```
Line 1303
```markdown
- [ ] Assembled .8B host batch: authenticate immutable114-weight cohort once
  per binding, reuse exact cold allocation analysis/certificates, seal fresh
  native roles once, index actual lease/access coverage. Current source/root/
  permit/generation/fence/cancel and physical range checks remain. Existing
  pre-node0 status clear permits removal of redundant4B upload/sync; no new
  sticky-status semantics or cap changes. Ten paths merged into ROOT ISO;
  frozen physical fixture passes full40+five-fault requalification, actual final
  host0/device0 and original owned closure. All14 pure metadata guards PASS,
  including three new lifetime/rebind/SSA/private-effect/alias guards. Matched
  API wave/ragged checks PASS full IDs/text/usage/finish and actual owned/source
  closure. Clean C1/C4 performance remains pending CPU/IO quiet clearance.
```
Line 1314
```markdown
- [ ] Native harness passes positive fixtures and rejects all named planted
  defects; independent oracle and selected-profile equivalence matrix pass.
```
Line 1316
```markdown
- [ ] Reused/ported implementation passes exact/approximate declared-contract,
  held-out quality where applicable, full-state/cancel/physical and native
  packaging/link checks independently of the harness's own controls.
```
Line 1319
```markdown
- [ ] QTIP-01..14: derived source codec/pack identity, transforms, held-out quality and physical kernel correctness pass independently of original model semantics.
```
Line 1320
```markdown
- [ ] HYB-01..18: exact source routing/draft/tap/mask/reduction and target-authoritative verification pass, including cases where a wrong draft is rejected or deeper drafting slows work.
```
Line 1321
```markdown
- [ ] GFX-01..18: WMMA/LDS caller/shape coverage, driver/compiler numeric gates and coherent-memory physical headroom pass; require matched complete-request gains. See the [50-test register](../../research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md#4-acceptance-register-50-planned-tests-not-implemented).
```
Line 1327
```markdown
- [ ] Complete current15 fresh matched API/HTTP for .8B and2B; ROOT1254 running. Then quiet C1/C4 and C8 only after both rate+wall wins, no hot compiler activity; previous .8B measurements remain historical.
```
Line 1328
```markdown
- [ ] Full assembled check.sh phase gate after CLI/source reconciliation; source12 gate18 remains the last accepted whole gate.
```
Line 1334
```markdown
- [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
```
Line 1335
```markdown
- [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
```
Line 1350
```markdown
- [ ] These are fit/admission results only. Physical correctness, continuation,
  replay, faults and state-history qualification remain required for each cell
  before production use; .8B real-model qualification is blocked on a qualified
  native/reference bundle, not on model-source visibility.
```
Line 1369
```markdown
- [ ] Real physical after-launch cancellation/fault and real-model shutdown
  remain required with the approved .8B source; source-free ownership success
  does not substitute for those device tests.
```
Line 1393
```markdown
- [ ] Execute both phases serially as soon as the approved .8B safetensor shard
  becomes visible to the connector. Do not download or substitute source.
```
Line 1420
```markdown
- [ ] Physical execution is currently blocked by provider identity, not code:
  the verifier is pinned to libcublas.so.12 bytes=105,140,976 SHA256
  d63456d94f1b8e2408a8a9538c8740eb474c9eba48a84f420b15e2e10fbcd048
  and libcublasLt.so.12 bytes=749,205,904 SHA256
  96ddf4891ca4f4ed1475966783a9185df2abd64a81c3cc713b96d036696fc541.
  Historical validated runs used
  /usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/, but those held
  DSOs are not visible through the current connector. The available Nix CUDA
  12.9.2.10 DSOs have different sizes/hashes. Do not repin or substitute them
  without an explicit source/provider qualification decision.
```
Line 1547
```markdown
- [ ] When the approved source tree, pinned native bundle payloads and pinned
  provider DSOs reappear, use this wrapper with a fresh evidence path; no manual
  phase ordering is required.
```

#### [.agents/plans/distributed-execution/TODO.md](../../../plans/distributed-execution/TODO.md)

Line 21
```markdown
- [ ] Evaluate layer, tensor/head, context and expert partitions as independent
  placement choices under source-specific partition algebra. Distributed full
  softmax summaries and recurrent state are different contracts; changed reduction
  or8/16-bit activation wire formats need explicit numerical profiles.
```
Line 25
```markdown
- [ ] Admit shared collective/IPC/RDMA backing, staging, graph and encoded-reader
  ownership through original per-physical-resource ledgers. UMA host-visible
  transfer is not discrete GPUDirect; port ratings/tunnels do not attest throughput.
```
Line 28
```markdown
- [ ] Later MoE EP/replicas/EPLB/communication overlap: preserve logical expert
  source IDs, topology/version guards, old/new migration readers and rank-agreed
  batch/graph/verification shapes. PDL requires actual eligible hardware; DBO is
  not generic one-GPU prefill/decode overlap.
```
Line 32
```markdown
- [ ] Later produced-state P/D/encoder separation and remote prefix hydrate:
  complete hybrid source/profile/tenant/root-frontier handoff, authenticated
  producer/consumer epochs, completion notifications and failure fencing. Heartbeat
  expiry or peer silence cannot reclaim unknown DMA or publish partial roots.
```
Line 36
```markdown
- [ ] Compare placement against local batching and capacity needs using actual
  directional links/host copies/crypto/collectives/stragglers and offered-load
  tails/goodput. Retain two-device/tiny-model and grouped-pipeline negative cases;
  no universal speedup from more ranks or deferred global-service descriptions.
```
Line 41
```markdown
- [ ] Preserve zero-network standalone execution; add capability/transport/placement seams through the same model/task/coordinator/resource authorities.
```
Line 42
```markdown
- [ ] Qualify optional local CPU/GPU/NPU split projection, expert ownership and prefill/decode placement with actual event/memory/power-fabric safety; Stage N is independent of CPU/GPU release.
```
Line 43
```markdown
- [ ] Begin authorized two-node layer-group plus local-state execution and immutable full-state hydration; then evaluate P/D and attention+state versus FFN/expert disaggregation.
```
Line 44
```markdown
- [ ] Extend tensor/head/pipeline/data/context/expert/sequence parallelism and collectives only where exact state partition algebra, source numerics and transport cost support them.
```
Line 45
```markdown
- [ ] Authenticate/version source/state/tenant/session epochs and complete transfers; loss/timeout/stale peers cannot publish partial roots or release unknown in-flight storage.
```
Line 46
```markdown
- [ ] Qualify topology changes only at committed frontiers and compare collocation against fast/slow/tunneled links, including real transfer/copy/crypto cost and fairness.
```
Line 47
```markdown
- [ ] Add a peer/transport/placement without rewriting model, task, coordinator or API; fleet SSH qualification alone is not distributed inference.
```

#### [.agents/plans/fabric-vnext-transition/TODO.md](../../../plans/fabric-vnext-transition/TODO.md)

Line 538
```markdown
- [ ] E01 original-HF general Qwen3.5/2B and real 27B; independent fresh47–50/long context CPU/CUDA/HIP/Vulkan.
```
Line 539
```markdown
- [ ] E02 vLLM continuous batching, persistent row slots, temporal prefill, all-domain paged/COW state, goodput; benchmark.
```
Line 540
```markdown
- [ ] E03 shared multi-model residency, replicas and hot reload.
```
Line 541
```markdown
- [ ] E04 true large dense SSD authenticated windows and physical streaming.
```
Line 542
```markdown
- [ ] E05 Gemma4 E2B/26B-A4B/31B complete native qualification, then new families.
```
Line 543
```markdown
- [ ] E06 Q4_K source kernel, Q1/Q2/Q3/NVFP4/EXL3/source derived quant and quality evidence.
```
Line 544
```markdown
- [ ] E07 sparse/QSA/GDN/MLA/Engram/MoE/MTP draft state and expert IO.
```
Line 545
```markdown
- [ ] E08 native ASR/TTS/codec/image/video/duplex and typed task pipelines.
```
Line 546
```markdown
- [ ] E09 NPU/graph/wafer/remote distributed placement and state bridge.
```
Line 547
```markdown
- [ ] E10 calibrated cost/autotune, matched vLLM/llama.cpp task benchmarks and release.
```
Line 578
```markdown
- [ ] Live insertion/replacement, heterogeneous/native shared residency,
  additional independent adapter retirement and context reinitialization.
```
Line 636
```markdown
- [ ] Broader qualified physical interop; general DAG/media/context,
  mixed backend/multi-source HF and pipeline CLI/API activation only
  through original qualified owners.
```
Line 708
```markdown
- [ ] Non-Linux bootstrap and general host-visible GPU/UMA backing
  aliasing beyond the qualified original coherent mapped producer.
  Broader family/codec/task
  registration, other resident formats, generalized persistent session storage, cross-provider restore and
  additional backend prefix eligibility remain open.
```

#### [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../../../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)

Line 318
```markdown
- [ ] Compile a standalone Rust program depending ONLY on zerogravity and run a permitted local source/model task end-to-end.
```
Line 319
```markdown
- [ ] Compile a standalone Rust program depending ONLY on zerogravity and embed/start/stop a live API server and submit a request with real emitted events.
```
Line 320
```markdown
- [ ] Separate zerogravity-serving crate builds and integration tests WITHOUT zerogravity-cli or Qwen/Gemma/GPU import.
```
Line 321
```markdown
- [ ] zerogravity-cli depends on zerogravity facade only (and conventional CLI/terminal/logging helpers); no private engine/serving internals.
```
Line 322
```markdown
- [ ] All existing CLI actions have programmatic API equivalent with matching errors, rights and result semantics.
```
Line 323
```markdown
- [ ] Server and direct SDK share loaded immutable model/physical backing and ResourceArbiter; no duplication by alias/listener.
```
Line 324
```markdown
- [ ] Server ingress/reload/shutdown while active sessions run does not change their source/model generation/root unexpectedly.
```
Line 325
```markdown
- [ ] Strict loopback/auth/body/stream conformance; slow/disconnected clients do not leak GPU buffers/HTTP queues.
```
Line 326
```markdown
- [ ] A source-specific novel model executes via HTTP with no model-specific server or CLI branches.
```
Line 327
```markdown
- [ ] Native media/structured task SDK output and server transport share typed event contracts; prepared vs committed vs delivered distinct.
```
Line 328
```markdown
- [ ] CPU-only build requires neither network stack nor GPU compiler and can run without an HTTP daemon.
```
Line 329
```markdown
- [ ] Rustdoc/examples plus crate/features docs show library-first usage before CLI-specific flags.
```

#### [.agents/plans/fabric-vnext/TODO.md](../../../plans/fabric-vnext/TODO.md)

Line 28
```markdown
- [ ] Confirm the user has expressly initiated the **read-only resync/revalidation phase**.
```
Line 29
```markdown
- [ ] Read the full frozen Fabric vNext pack and literal user amendments, then AGENTS.md and current owner plans.
```
Line 30
```markdown
- [ ] Inspect current live HEAD, branch, checkout, recent commits, in-flight agents and true Cargo feature/dependency graph. Protect third-party work.
```
Line 31
```markdown
- [ ] Reconcile current source/architecture docs/active TODOs with historical 26-Oct analysis; classify old path anchors obsolete/new/already done.
```
Line 32
```markdown
- [ ] Reconfirm current in-source model families, generic semantics, numerical policies, physical provider, queues, state publication, resource services and source ownership.
```
Line 33
```markdown
- [ ] Reconfirm current model-neutral engine/SDK/CLI/serving responsibilities and look specifically for newly added server/engine library work.
```
Line 34
```markdown
- [ ] Re-evaluate public zerogravity facade + standalone zerogravity-serving crate + thin CLI against exact new code; revise module names/ownership for simplicity without weakening the newest user decision.
```
Line 35
```markdown
- [ ] Validate distinction among mathematical region, native ModelAssembly and multi-model TaskPipeline; complete-domain state and typed media clocks.
```
Line 36
```markdown
- [ ] Crosswalk every source/design gap with the current active P00–P23 workstreams, including source/quality/physical and model/backend holds.
```
Line 37
```markdown
- [ ] Produce source-grounded diagram, gap table, revised implementation plan, test evidence ledger and explicit remaining decisions. **Stop without coding.**
```
Line 41
```markdown
- [ ] Receive explicit user permission to start implementation after the source-grounded resync.
```
Line 42
```markdown
- [ ] Freeze a reproducible implementation/test baseline without corrupting active work.
```
Line 43
```markdown
- [ ] Introduce minimal generic SemanticProgram/closed-region and prepare/bundle paths from existing ForwardPlan; avoid second IR.
```
Line 44
```markdown
- [ ] Remove family math and source-specific source/ABI recipes from generic core, artifact, GPU and serving implementations.
```
Line 45
```markdown
- [ ] Refactor model family crates and reverse dependencies, no GPU → Qwen/Gemma import.
```
Line 46
```markdown
- [ ] Extract one model-neutral zerogravity-engine or equally enforceable cohesive engine boundary; one TaskCoordinator/StateRoot and physical ResourceArbiter.
```
Line 47
```markdown
- [ ] Provide source-qualified model instance/session/TaskDriver interfaces and cold built-in registration, not model-name switches in runtime.
```
Line 48
```markdown
- [ ] Implement public zerogravity Rust library for ALL functionality (run, inspect, load/pull/cache, admin, device planning, pipelines, metrics and serving).
```
Line 49
```markdown
- [ ] Create independent, embeddable **zerogravity-serving** Rust library for HTTP/OpenAI/Responses/stream/media service protocols and lifecycle; no CLI/model-kernel imports.
```
Line 50
```markdown
- [ ] Make zerogravity-cli ONLY call exported zerogravity library and own args/env/terminal/signal/output.
```
Line 51
```markdown
- [ ] Prove separate library embed and server start/stop, direct run and HTTP share same model/resource/state; strict auth/stream/errors.
```
Line 52
```markdown
- [ ] Prove Qwen3.5 0.8B/2B source-real CPU and selected GPU state/numeric/regression gates survive changes.
```
Line 53
```markdown
- [ ] Add Gemma source-real model through same engine and server without source-specific allocator/HTTP/scheduler branching.
```
Line 54
```markdown
- [ ] Record accepted and failed/unsupported paths per actual profile/driver/model/corpus and explicitly leave unrun hardware cases open.
```
Line 58
```markdown
- [ ] Persistent GPU slots, incremental row metadata, actual async bounded step submission and retirement.
```
Line 59
```markdown
- [ ] Native source-qualified continuous batching, real temporal prefill/decode overlap and fairness/ageing.
```
Line 60
```markdown
- [ ] Paged and complete-domain hybrid state/COW/prefix checkpoint reconciliation including sparse and recurrent state.
```
Line 61
```markdown
- [ ] Region fusion/capture/device-native feedback; optional speculation and draft/target full state semantics.
```
Line 62
```markdown
- [ ] Unified physical residency and SSD streaming on one source identity with byte-budgeted cache and real completion.
```
Line 63
```markdown
- [ ] Qwen3.8 27B exact source/CPU/selected GPU, Gemma E2B→26B-A4B→31B independent functionality; then richer sparse/quant targets.
```
Line 64
```markdown
- [ ] First real non-token task and multi-model typed pipeline via same public library/engine/serving.
```
Line 65
```markdown
- [ ] Qualified CPU+GPU+NPU, local split and authorized remote region workers only with actual source/state/physical/latency proof.
```
Line 66
```markdown
- [ ] Matched vLLM/llama.cpp complete-request/quality/TTFT/ITL/P95/goodput/memory/energy benchmarks and negative findings.
```
Line 67
```markdown
- [ ] Minimality/extension drills for new model, novel stateful op, backend, task, transport with measured shared source change radius.
```
Line 68
```markdown
- [ ] Consolidate normative docs/public whitepaper/current status after actual implementation acceptance.
```
Line 72
```markdown
- [ ] Keep this plan set internally linked and consistent with the canonical current handoff and four-file planning spine.
```
Line 73
```markdown
- [ ] Revalidate source-dependent statements against current main before implementation; historical SHAs remain provenance only.
```
Line 74
```markdown
- [ ] Keep the next-agent prompt source-first: read the canonical handoff, current status/traceability, then this plan; do not reconstruct deleted archive snapshots.
```
Line 75
```markdown
- [ ] Later: enforce Cargo acyclic layering including serving→engine and facade→serving and CLI→facade.
```
Line 76
```markdown
- [ ] Later: public zerogravity-only embedded Rust direct run/server examples compile without CLI, with one shared model/ResourceArbiter and exact source states.
```
Line 77
```markdown
- [ ] Later: source/semantic/quality/physical/serving/multimodal/distributed acceptance gates defined in IMPLEMENTATION_AND_ACCEPTANCE.md and original project owners.
```
Line 78
```markdown
- [ ] Later: no vLLM/llama.cpp performance parity claim absent true matched workload/driver/profile/quality evidence.
```

#### [.agents/plans/memory-and-streaming/TODO.md](../../../plans/memory-and-streaming/TODO.md)

Line 22
```markdown
- [~] Physically qualify each admitted context independently. Preserve current
  F32/F32/BF16 two-root semantics; never change precision/source/root semantics merely
  to make a cell fit. Public CUDA serving passes4K/8K/16K for both0.8B and2B with exact
  replay/frontiers and clean retirement;1K/2K separately retain all42/finite-state
  qualification.32K now has split status. The exact direct optimized0.8B32K
  retained qualifier has one full current-path pass in185.18s with exact replay,
  independent sessions, exact producer frontiers and clean shutdown. The next identical
  direct trace run was externally SIGKILLed at~80.7s after >60s of execution. Thus
  0.8B32K model capability is positively established once.2B32K public load succeeds and
  is now localized to a real long-context response deadline rather than infrastructure:
  current matched optimized runs survive normally to the retained SDK's600s
  first-response timeout (~616–617s total) without SIGKILL. Do not treat this as
  VRAM/admission failure. Simple partial-resident source placement (~2.9GiB resident),
  state-path-first pack ordering and a16MiB serial source page did not materially move
  the timeout, so those experimental production changes were removed. The obsolete
  CUDA-forward attention reserve is now removed from the real admission/ownership graph:
  the selected tile-local kernel uses no global scratch, saving138,428,516B at32K. This
  makes the low-level two-root2B32K inventory fully resident. Public active1 still
  retains four **logical** lifecycle roots, but the paged-state inventory now stops
  preallocating unreachable duplicate KV pages: active current roots own complete page
  sets while snapshots/displaced/Pending candidates share immutable prefixes and reserve
  only bounded divergent COW/appended pages. This preserves lifecycle authority and makes
  explicit paged2B32K fully weight-resident. Same-capacity1024-token public A/B improves
  283.22→28.56s, and full32766-token paged serving passes in224.80s. The21 Nov generic
  smart-config layer supersedes the fixed Contiguous default: canonical `QwenCuda` uses
  Enabled mode and Auto selects Paged64/64 when it preserves weight residency, while user
  values still win per knob. Final CUDA admission independently re-observes free VRAM from
  the original actor and clamps the provider envelope before allocation.
```
Line 50
```markdown
- [~] Preserve complete recurrent/conv/KV state history, chunk continuation,
  cancellation/quarantine and readback owners at512/1K/2K/4K/8K/16K, then32K.
  Public4K/8K/16K execution proves the current chunk-continuation/serving path;0.8B32K
  has one full retained public-SDK pass and2B32K now passes the full32766-token retained
  cell under explicit Paged64/64 in224.80s. Canonical default2B32K/1024 also physically
  Auto-selects that paged policy and passes through the live actor-side VRAM clamp. The
  independent populated all42 archive is absent on L5, so32K **numerical** closure remains
  open; use the retained32768 qualifier and current smart/storage policy rather than
  adding another context fixture or restoring the obsolete refusal assumption.
```
Line 63
```markdown
- [~] Bounded completed-root backing reuse is adopted in the shared resident layer.
  `ResidentPool`/`BackingPlane` retain one charged physical allocation while every
  checkout receives fresh `BufferLeaseId`/allocation generations. `ResidentReadback`
  and `ResidentReady` retain the checked-out lease/use; a set returns idle only after
  the device ledger proves every backing view idle. Failed/unknown retirement poisons
  the use and fences/quarantines instead of reusing it. CUDA-forward/HIP source
  sessions install this pool through `install_window_root_pool`. Remaining work in
  this roadmap item is the broader authenticated transfer-slot/ring and physical-
  backing identity adoption across source/staging paths; do not add another root pool.
```
Line 78
```markdown
- [~] The first CUDA-forward source-page transfer cleanup now uses the existing
  **owned authenticated window** boundary directly. `TensorWindow` remains the exact
  source/cache/authentication owner and already carries the real `TransferStaging` lease;
  CUDA wraps only that owner in an `Arc`, installs it in the page's existing pending state
  before enqueue, and the original actor reuses its generic bounded owned-window H2D
  primitive. The existing page+consumer `sync_buffers` checkpoint is still the only serial
  reuse boundary. No payload `Vec`, second `Bytes`, CUDA pinned staging allocation, new pool
  or new retirement ring exists on this path; HIP/non-CUDA serial representation remains
  unchanged by cfg. The earlier `b839920` source-side pinned experiment is superseded: the
  CubeCL pinned `Bytes` controller has no cheap `duplicate`, so `bytes.clone()` deep-copied
  to Native and the generic writer then staged to pinned again. A cache-promotion variant
  (41.00s) and moving the pinned `Bytes` directly into the writer/drop-queue lifetime
  (44.88s) were both rejected against the same 2B/32K Contiguous/Streamed prompt48 cell.
  The final retained-owner actor upload passes that exact cell at **38.46s**, versus39.36s
  at `b839920` (~2.3% faster), with exact replay/frontiers, independent sessions and clean
  shutdown. The earlier direct SSD→pinned/cache-bypass prototype remains rejected at41.77s.
  The next simple overlap attempt is now rejected too: generalizing the existing two-slot
  retirement ring to CUDA while keeping one device page/same stream passed strict checks,
  but matched same-tree Contiguous/Streamed2B32K/prompt48 measured **38.323s serial vs
  39.281s ring** (~2.5% slower). The Qwen consumer/selector and temporary Contiguous policy
  switch were removed; an Auto control at24.267s chose paged state + resident weights and did
  not exercise this fallback. Keep the reusable mechanism: CUDA `OwnedCudaEvent` and HIP
  `OwnedHipTransferRetirement` directly implement `RetirementMark`; the zero-cost
  `CudaTransferRetirementRing<Owner>` / `HipTransferRetirementRing<Owner>` aliases reuse the
  existing generic bounded ring with no wrapper allocation or model policy. These dormant
  primitives are available to Gemma, larger streamed models, other CUDA/HIP devices or
  workload shapes that can separately prove exact ownership/admission and a measured benefit. Do not re-enable the
  rejected Qwen one-page selector merely because the primitive exists. A future second device
  page or copy stream still needs separate physical admission and a real workload case that
  requires streamed weights. No benchmark fixture/evidence pin was added. Direct/async source
  IO remains future work only if it composes with the verified cache/miss policy instead of
  bypassing it.
```
Line 110
```markdown
- [~] **25 Nov matrix window/transfer follow-up:** `7b36a879` and
  `0342e103` share authenticated window row validation, original owned CUDA
  H2D for cold packing, and the existing streamed pending/reuse checkpoint;
  resident access is direct, HIP retains its actual event retirement ring.
  Portable serial staging has an admitted copy/bounce bound. No new page
  allocator or cache. `fdfb467f` real Qwen 0.8B resident/streamed exact
  B1 full logits/all42 and native B4 tokens/scores/all42, streamed
  cancel/discard/retry, SDK C1 and native HIP regressions pass. Fresh
  compiler contexts avoid the cumulative PTX limit hit in the first
  combined comparison; do not raise the budget.
```
Line 133
```markdown
- [~] Canonical physical buffer identity now exists in the model-neutral device
  ledger. `DeviceBufferIdentity` is an opaque process-local **ledger namespace +
  allocation owner + exact byte range**: direct allocations are owned by their original
  lease allocation, while pooled/aliased views name the retained `DeviceBackingId`.
  The non-wrapping ledger namespace prevents identical local lease/backing counters from
  separate resident services from comparing equal. Equality/`same_allocation`/`overlaps`
  therefore describe real storage rather than hashes, chunk coordinates or backend
  handles. `DeviceEventLedger::buffer_identity` is the sole public constructor, and
  production overlapping-alias admission now uses the same identity semantics. The first
  resident consumer is the source-page immutable-cache/output alias guard: both HIP and
  CUDA paths validate all outputs through shared `ResidentService::overlaps_any`, which
  checks service ownership and performs one ledger lock with no heap allocation or
  per-lease identity field. The same primitive now replaces backend-handle range checks in
  the native B4 embedding preparation path for output/table/status and feedback aliases;
  its four-packet diagnostic pairwise check simply reuses `overlaps_any`. The production
  CUDA-forward body now has the first **prepared-set** consumer too: shared
  `ResidentService::pairwise_disjoint` validates the complete deduplicated resident lease
  set under one ledger lock before binding, while `BufferRange`/`OwnedRanges` remain only
  for their legitimate kernel-handle geometry role. The prepared streamed BF16 vocabulary
  head now reuses that same helper for its weight-staging/input/output lease triple, so
  distinct logical lease IDs cannot hide overlapping physical backing before the existing
  two-slot authenticated retirement ring starts. The ring, source-owner lifetime and
  same-stream overwrite/retirement protocol are unchanged; no second transfer abstraction
  was added. The production HIP resident-text path now uses the same authority too:
  cold workspace owners are pairwise ledger-checked once, while per-request root binding
  uses a one-lock incremental disjointness check against that already-validated workspace
  plus earlier new roots. This preserves the old O(root*workspace + root²) validation shape
  instead of rechecking workspace² on every token, and keeps exact handle ranges only for
  execution-view length/binding geometry. The helpers allocate nothing internally and cache
  no identity into leases. HIP source/public composition checks and the two existing host
  source-admission tests pass; X2 physical execution remains environment-gated. Existing B8
  public-SDK Contiguous/Paged execution remains exact/clean, and the retained 0.8B
  context1024/prompt48 public-SDK replay cell passes again after the shared helper refactor
  with exact tokens/frontiers, independent sessions and clean shutdown. No new alias fixture
  was added. Six backing-ledger tests cover cross-ledger separation, direct-vs-backed
  identity, exact offsets/ranges, overlap/disjoint aliases, continuous charge, cancellation
  and unknown fencing. Remaining adoption is to query this identity only where additional
  graph views or transfer consumers actually need it, without mandatory hot-path bookkeeping.
  Encoded/captured/queued readers still remain part of the broader retirement work.
```
Line 172
```markdown
- [ ] Add measured lifetime-aware scratch reuse/phase lending only when no live
  root, graph, transfer or reader needs the range. Price borrowed capacity,
  old/new COW copies and following decode residency; do not import a hidden arena.
```
Line 175
```markdown
- [ ] Protect demand/decode hotsets from transient prefill and unused predicted
  reads; compare protected segmented/recency/frequency policies under topic shifts.
  Different source codecs use byte-size classes under one cap. Cache policy may
  change residency, never source routing, expert count or arithmetic silently.
```
Line 179
```markdown
- [ ] Separate known source lookup IDs, dense next-layer windows, produced-state
  restore and predicted expert prefetch, while sharing fair bounded IO/host/device
  admission. Optional direct/async IO retains the same hash/short-read/cancel
  contract. A fully resident path performs no mandatory cache-miss bookkeeping.
```
Line 183
```markdown
- [~] Common-frontier prefix reconciliation is now implemented model-neutrally in
  `zerogravity-engine::state_cache`: `PrefixDomainCheckpoint` supplies each required
  domain's retained-through frontier and zero-based checkpoint alignment, and
  `reconcile_prefix_frontier` returns the largest request-bounded frontier legal for
  every domain. The hot check is allocation-free O(domains), uses an overflow-safe
  bounded LCM and returns0 when no nonempty common aligned checkpoint exists. Exact
  partial-tail COW is **already closed by the existing paged-state path**, not by this
  frontier algebra: `share_prefix` retains an immutable physical tail page with a narrowed
  valid extent; `fork_for_append` transactionally allocates a fresh page and emits a
  source→target copy for exactly the valid tail; the append plan pins both handles, the
  resident submission clones those Read/Write leases until physical completion, and only
  Ready candidate pages can enter the atomic root/domain swap. Displaced domains drop only
  after the new root commits. Existing physical materialization/boundary/source-fork
  qualifiers prove fresh generations, immutable source bytes, exact partial-tail copy,
  zero inactive tail and complete retirement. Do not add a second COW owner abstraction.
  Approximate truncated replay and moved-message reuse stay outside exact mode.
```
Line 199
```markdown
- [ ] For dense27B, compare layer-major/row-cohort source-window reuse against
  extra activation spill, retained states, IO amplification and fair decode
  progress. First correct execution may itself require streaming; no full-resident
  runtime is assumed feasible under the declared5GiB target.
```
Line 204
```markdown
- [ ] **Next SSD source execution:** integrate accepted original-index
  owned windows and an async I/O/readiness model with
  original CPU/GPU TensorSource and BufferLease, cancellation,
  cache/eviction/ABA and independently trained full-logit/StateRoot
  parity on real large weights.
```
Line 210
```markdown
- [ ] Shared one-process pipeline residency: source-exact immutable
  model/component buffers, per-session private StateRoots, one
  ResourceArbiter (UMA/GPU/RAM/SSD and device queue), cross-model
  lease/zero-copy only when physical placement, codec and lifetime
  permit it. Do not replicate weights per route or release a
  GPU buffer before actual completion/quarantine retirement.
```
Line 216
```markdown
- [ ] Prioritize Qwen3.5 2B resident then Qwen3.8 27B SSD
  streaming and Gemma4 E2B/26B/31B, then sparse Qwen Flash-Next
  learned 51B n-gram bank and 4B MTP head placements. Compare
  source-real logits, resident/streamed StateRoot, cold/warm
  TTFT/ITL, I/O/read amplification and throughput with full
  physical/cancel/error gates; live audio's soft deadline may
  demand resident codecs and refuse cold SSD layouts.
```
Line 224
```markdown
- [~] Host scopes share one original physical backing constraint
  (cbd2c119/197c2e26); all host lease admissions/retirements/partitions use
  the same arbiter. First observed ceiling and later known cgroup constraint
  separate; actual source/control/context cold fit, no hot OS polling.
  Qualified HIP intersects driver/local VRAM without summing host/GTT.
  Real CUDA and HIP source regressions pass; initial lifetime-upper-as-growth
  check corrected without weakening logical bound. Remaining direct/legacy
  unadmitted owners, general UMA backing alias mapping and non-Linux/OS
  hard limits still need qualified consumers. a6548863 shares
  original Linux HIP preadmission with the ordinary portable owner and
  guarded exact-adapter Vulkan local fit; same declared physical placement
  does not establish common backing or zero-copy. Actual portable HIP/Vulkan
  two-source healthy/unknown and peer refusal/retry pass.
  3b5a520d/fc38db03/e1decff5 close bounded named Linux Vulkan original
  service reuse and local fit; actual cold peer refusal/raced/warm reuse
  and independent envelope retirement. ce83cc18 exposes actual retained
  capture/cache/pin/accepted replay facts without another backing owner;
  original retirement/unknown retention remains authoritative.
  14bbbd48/5d952364/5a7535e7 qualify exact coherent Vulkan host producer
  on original managed backing/range; synchronous borrowed copy under
  exclusive Write and actual prior barrier, original Ready, no second
  charge. Actual GPU full/subrange/neighbor consumption and retirement,
  foreign/extent/duplicate/HIP refusal. General device-write host reads,
  foreign imports and aggregate UMA capacity remain unqualified.
```
Line 248
```markdown
- [ ] **Paged hybrid state allocator:** extend original leases/StateRoot with
  finite page pools/block tables, generations, valid tails, charged metadata
  and peak COW/candidate memory. Retain a qualified contiguous policy and typed
  recurrent/conv checkpoints. Pin encoded/captured/queued/in-flight readers;
  reclaim only after real completion, preserving cancellation/quarantine.
  Design and physical acceptance: [batching/paged state](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#paged-state-allocator--memory-plan).
  Signed `0027c28` lands the logical-only shared block-table/COW planner:
  exact source/numerical/domain/layout + semantic page/unit compatibility,
  immutable full-page sharing, partial-tail COW, transactional allocation
  refusal and copy/write owner pinning. It deliberately owns no device allocator
  or Ready/root authority. Signed `54340a6` now binds it to a finite
  `ResidentPagePool` over existing `ResidentPool`/`ResidentLease` physical
  backing/generation/event/quarantine ownership. The CUDA physical qualifier
  passes finite pressure, fresh reuse generation, fork/read pinning, completed
  GPU readback reuse and submitted-unknown fencing/quarantine that diagnostic
  sync cannot reclaim. Signed `1eb6e0f` adds actual COW materialization under
  those original leases/events: fresh-page zero, partial-tail device copy and
  append H2D ranges physically pass page2048/unit512 with valid[2048,512],
  immutable source, zero inactive tail and complete retirement. Model KV
  block-table lowering remains open; recurrent/conv domains remain typed
  contiguous checkpoints. Signed `3ac2059` adds a typed paired K/V paged-domain
  representation and bounded gather-to-contiguous adapter. RTX3060 frontiers3/4/5
  around a four-token page match exact contiguous K/V bytes under a four-page
  peak cap, including boundary COW, full-page sharing/backing reuse, immutable
  parents, zero tails, capacity refusal and final release. At `3ac2059` it was
  not yet selected by `ResidentSession::Domain`. Signed `dc6a188` adds transient typed K/V
  staging plus device-to-device scatter from the unchanged contiguous candidate
  ABI into private pages. Physical prior3->candidate4 stays under one original
  flight, does gather2/prefix-copy2/scatter-COW2/scatter-append2 with no host
  readback after input, preserves the parent and retires all pages. Session
  integration and full-model parity remain the next allocator/COW gate. Signed
  `53336b3` adds the canonical paged-KV `Domain` representation and the exact
  original root-swap helper used by single-session commit; physical roots0->3->4
  publish with initialized page ownership, exact displaced parents and full
  retirement. Production ordinary sessions still select contiguous KV. Admission
  review rejects a separate full prior+candidate staging pair on top of paged
  state because that becomes a third state-sized envelope at full context.
  Signed `ef9e4d4` adds the ordinary KvInPlace execution contract: exact fresh
  prior/candidate staging alias, no zero/prefix-copy preparation, physical
  prefix/new-row/tail exactness and clean retirement. Next split ordinary root
  storage into admitted vector/page/staging pools, allow only exact initialized
  current-root full pages as inherited Ready state, and add paged snapshot/read/
  restore before selecting the production session route. Signed `93468b1`
  closes those semantic gates: paged partial/full snapshot +4->3->4 restore pass;
  Ready requires only new/COW page Writes and proves2 inherited full pages at
  4->5. A pure hybrid inventory plan now proves vector/staging/page maxima stay
  inside the old root byte envelope and rejects insufficient fork headroom.
  Signed `cb57e1d` constructs the real Vector/staging/page pool owner and
  verified-source installer. Physical4-vector-root +1-staging +24-page maximum
  equals the old67584-byte envelope exactly, reuses all idle backing and retires
  to resident0. Initial hybrid roots are zeroed Vector + empty paged KV; candidate
  allocation still refuses without the current root. Signed `b9b04aa` wires
  current-root-aware candidate execution: Vector candidate + one staging set +
  per-KV paged append under one exact submission, gather before the ordinary body,
  scatter after, Ready only for Vector/fresh-COW outputs and paged Domain creation
  after completion. Physical one-Vector/two-KV base3->4 is exact with gather4/
  scatter8, five Ready outputs, exact continuation/tails and final resident0.
  Signed `1413f72` adds the explicit low-level source policy while production
  registration stays Contiguous. Paged policy installs the accepted hybrid pools
  only for explicit page_tokens/max_append_tokens, enforces B1 and append bounds,
  and has an original-HF Contiguous-vs-Paged full-vocab/all42 page-boundary
  differential. The real L5 managed cache now contains approved0.8B/2B snapshots;
  original0.8B page4/append4 passes full-vocab/all42 at3/4/5/9.
  Signed `398e446` adds the matching paged B1 lifecycle target:
  prelaunch cancel, abandoned Ready, cancel-after-Ready discard, page-boundary
  commits, exact all42 restore and shutdown. Signed `3041457` corrects restore
  qualification to fresh root/epoch publication at the saved frontier.
  Cold-paged0.8B lifecycle is accepted by retained exit0 dotlink job
  `9feb1394...` with `contiguous_warmup=false`, exact lifecycle/all42 and
  shutdown. Signed `e6aac53` leaves the qualifier cold-only. Other null-exit
  attempts are signalled-Bubblewrap infrastructure events with zero cgroup
  OOM/pids and no observed dotlink restart/poll-failure evidence, not model
  failures. Deployed dotlink v0.17.3 records a signalled child as
  `Completed + exit_code=null + success=false` via `ExitStatus::code()==None`;
  main's richer signal enum is not deployed. A direct no-inner-supervisor run
  still reproduced null exit. Dotlink v0.17.4 follow-up corrects the earlier
  quiet-job interpretation: every connector-initiated stop is now logged, and
  the relevant window contains only an explicit `job_cancel`; a silent long
  sleep survived until cancellation. Earlier SIGKILL9s therefore belong to the
  surrounding harness/orchestration layer, not a dotlink quiet-job watchdog.
  With a heartbeat sidecar used only as harness plumbing and a foreground model,
  original2B
  page4/append4 is accepted: `38c1f321...` differential exits0 in703.17s with
  full-vocab/all42 exact at3/4/5/9; `744f36fd...` cold lifecycle exits0 in
  438.18s with exact cancel/abandon/restore/all42/shutdown. Signed `6b920a0`
  owns the native-GPU harness repair: reuse existing Bubblewrap user/PID
  isolation, seccomp-deny socket/io_uring creation when Bubblewrap networking is
  shared, retain outer user+net unshare otherwise, expose `--isolation-info`,
  and require `--require-private-network` for loopback callers. Signed `4688cba`
  adds recognition of an already-entered child netns only when self is loopback-only,
  PID1's network view differs and no socket FDs are inherited.31/31 harness tests
  plus real child-net loopback+CUDA smoke pass. Direct shared-net L5 still refuses;
  an explicit `bwrap --unshare-net --bind / / --dev-bind /dev /dev --` wrapper can
  supply the required private loopback namespace. Both small approved models clear source-real paged B1
  state/lifecycle. **19 Nov original0.8B also clears true in-flight cancellation:**
  a real post-enqueue/pre-Ready launch cut proves Vector/staging/page ownership is
  held until known physical completion, cancellation retirement creates no Ready
  or initialized candidate Write, committed root/all42 stay exact, pool occupancy
  returns exactly, replay continues and shutdown is clean. A deliberate submitted
  future drop proves the existing fail-safe unknown path fences the service and
  quarantines the pending event,396 handles and completion owners without pool
  reuse or root publication. Two externally SIGKILLed attempts remain incomplete;
  the terminal known/unknown runs pass. **19 Nov high-level selection is now
  explicit but still non-default at the19 Nov checkpoint:** `QwenCudaWithStatePolicy`
  carries public `QwenCudaStatePolicy::Paged`; the21 Nov smart-config layer supersedes
  the fixed Contiguous default while retaining this API as a user override. The
  `page_tokens` remains explicit. Native rows4/8 now share the same Hybrid pool
  and per-lane candidate abstraction: paged gather/body/scatter stays under the
  original cohort submission and only actual fresh/COW outputs can become Ready.
  Contiguous B8 keeps its existing optimized KV transition; paged uses the simple
  already-qualified `KvInPlace` append path. Focused selector/policy, strict clippy
  and serving-composition checks pass. The compact original0.8B native transport
  parity cell is now terminal-green for B2/B4/B8 prefill/decode/all42 (306.84s,
  clean shutdown); two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK is also terminal-green with8 concurrent page-boundary requests,
  native B8 on both Contiguous/Paged, exact returned IDs and clean shutdown
  (340.78s). Public HTTP now passes the same workload under the proven child-private
  netns: native B8 on both, exact IDs, clean shutdown in358.07s. Prefix reuse and
  overlap are still later.
```
Line 367
```markdown
- [ ] **Complete-domain prefix reuse/COW:** the first physical fork substrate is
  accepted. `ResidentSession::fork_shared_prefix` seeds only a fresh destination,
  validates same source/service/capacity/all domains and publishes cloned immutable
  owners under the destination's own replacement root; resident-text usage additionally
  requires the same resident model. Original0.8B paged page4 prefix3 -> fork ->
  append1 matches independent replay for full logits/all42, keeps the cached snapshot
  immutable and retires cleanly in179.13s. No replay/readback/copy occurs at fork.
  The bounded lookup/eviction substrate is now implemented in the engine:
  `2df8cbb3` supersedes numeric compatibility placeholders:
  `PrefixCompatibility<K>` binds the actual typed prepared state key and sharing
  scope; `PrefixCache<U,T,K>` keeps exact units + immutable `Arc` payloads under
  entry/weight caps, does allocation-free greatest-prefix/newest-tie lookup, refreshes
  duplicates and evicts FIFO. It creates no restore authority. **Explicit scoped
  worker integration is now accepted:** nonzero `PrefixSharingScope` travels beside
  the admitted request; ordinary requests stay isolated, explicit SDK calls opt in.
  Restore is allowed only into a fresh executor state and must match its actual
  frontier; cache insertion happens only after committed state-only prompt progress.
  Qwen enables retention only for paged state, with model-local `active` entry and
  `active*context` semantic-token bounds. Original0.8B page4/max_append64 prompt65
  physically proves65 warm /1 same-scope /65 different-scope model-token work,
  identical generated ID and clean retirement in172.98s. The first run exposed and
  fixed cache-before-resident retirement ordering. Trusted server-side HTTP scope
  injection is now accepted: one `ServerBuilder` scope is fixed by the embedding
  application, absent from the wire format, and unaware services fail closed. The
  physical original0.8B prompt65 HTTP proof records65 warm /1 same scope /65 different
  server scope with exact output ID and clean shutdown in171.97s. **Actual FIFO/
  weight eviction with live snapshot owners and explicit stale-scope cache invalidation
  is now accepted.** `invalidate_prefix_scope` is the trusted retained-cache purge and
  reports exact removed entry/weight totals; it does not cancel already-admitted
  work. Stop/drain stale-scope admission first; server stop/scope switch alone does
  not purge.
  Qwen uses `2*active` entries and `active*context` semantic weight. Physical active1
  page4/max_append64 proves prefix64 FIFO oldest miss/newer hit, purge2/128 + invalidated
  scope miss, and independent512-weight pressure: prefix320 hit1 while evicted prefix256
  makes prompt257 replay257; final purge2/448, repeat purge0, clean shutdown in
 179.12s. **Externally imposed resident page-pool pressure is now accepted:** a
  qualification-only owner pins real pages from the same finite pool around a cached
  prefix64. Original0.8B page4/max_append64 holds5952 pages, fills6144/6144, gets
  prelaunch Capacity without root mutation or vector/staging leakage, then after
  release reproduces the complete baseline logits exactly and retires all pages
  before clean shutdown in168.51s. One startup SIGTERM attempt is incomplete only.
  Minimal production diagnostics expose current prefix-cache occupancy/bounds and
  paged-pool allocated/idle/occupied/max/page-byte values. No cumulative hot-path
  pressure counters were added. External host/device OOM and future multi-checkpoint
  domain sets remain outside this checkpoint.
  **25 Nov typed compatibility/admission follow-up accepted (`2df8cbb3`):**
  original resident service/plan/source/geometry/numerical/port/storage identity
  is shared by snapshots and sessions; independent preparations cannot reuse state.
  Restore/fork validate source/service/capacity/complete-domain/lease generations
  and paged logical frontiers and publish through the same root swap. State-only
  lookup excludes the last token (prompt64 against cached64 replays64, correct
  output). Admit cache backing before native prep; bound retained token arrays
  plus one incoming prefix; charge actual variable cloned snapshot metadata
  alongside existing control allowance. Drop cache and backing before resident
  retirement. Physical fork/restore, paged/contiguous B1, scoped reuse/eviction/
  exact-length/HTTP and native HIP regressions pass. No new portable persistence
  or cross-owner/provider restore. Missing recurrent state still requires an
  earlier complete checkpoint/recompute, never a KV-only full hit. Exact gates and serving owner:
  [prefix design](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#complete-domain-prefix-reuse-and-cow--memory-plan).
```
Line 441
```markdown
- [ ] Extend to other qualified resident layouts/providers and general
  compatibility/security/tenant store UX, disk capacity and
  restore-versus-recompute. Diagnostic portable checkpoints are not
  product cross-provider persistence.
```
Line 445
```markdown
- [ ] Add immutable source extents and bounded coalesced IO/materialization with stable logical tensor identity, genuine copy readiness and original IO/device reader leases.
```
Line 446
```markdown
- [ ] Protect encoded-but-unsubmitted/captured expert reads and generation ABA; support mixed-codec expert size classes under one byte cap, source-exact routing and hot-cache preservation.
```
Line 447
```markdown
- [ ] Add bounded PLE/Engram lookup rows and separately governed disk state/media tiers; fully resident execution must incur no mandatory IO or host cache dispatch.
```
Line 448
```markdown
- [ ] Test source-exact resident/streamed parity, short/corrupt IO, cancellation, safe victim refusal, SSD QoS and actual physical lifetime before eviction/free-space claims.
```
Line 449
```markdown
- [ ] Optional direct/async/platform IO needs equivalent semantics and explicit support; large memory-pressure/SSD experiments require approved hardware/source scope.
```
Line 451
```markdown
- [ ] Distinguish logical envelope retirement from driver allocator pages/pools, fragmentation, cross-process use and actual OS release. Driver VRAM/GTT usage/max counters are not reservations or immediately free bytes.
```
Line 452
```markdown
- [ ] Prove trusted teardown/recovery before reclaiming unknown-work handles or clearing a fence. Diagnostic service sync/readback permits inspection/exit only and cannot synthesize Ready, retire unknown events or authorize reuse.
```
Line 529
```markdown
- [ ] SSD-01..32: run the [full source/residency suite](../../research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md) for each claimed backing/backend; mock tiers cannot qualify physical IO or trained streaming.
```
Line 530
```markdown
- [ ] SSD-14/15: encoded-but-unsubmitted, queued and captured readers prevent generation-ABA slot reuse through actual GPU completion/cancellation.
```
Line 531
```markdown
- [ ] SSD-21/22/24: mixed Q2/Q4 expert sizes share one byte cap with safe victims and fair progress; hot-cache retention cannot bypass admission.
```
Line 532
```markdown
- [ ] SSD-32: an authorized original trained streamed model matches complete resident logits/StateRoot; measure cold/warm IO, staging, OS headroom and genuine resource lifetime.
```

#### [.agents/plans/model-acquisition/TODO.md](../../../plans/model-acquisition/TODO.md)

Line 377
```markdown
- [ ] Extend advanced forced interactive/JSONL and aggregate component
  control over independently published original receipts; keep exact
  provider refusal and cancellation semantics.
```
Line 381
```markdown
- [ ] Canonical source-pull execution order (18 Oct decision): Qwen3.5 .8B/
  2B, Qwen3.8 27B; Gemma4 E2B/26B-A4B/31B, each exact chosen GGUF
  quants or indexed original safetensors; QwenImage2.1 original
  Diffusers components; Qwen3 TTS/ASR; Whisper; NVIDIA Canary and
  NeMo Parakeet; Qwen3.8 Flash-Next original plus separately sourced
  Q2/~3.5-bpw/Q4 quants and independently verified MTP/n-gram
  embedding banks. Do not guess literal Q3.5 quant tags or conflate
  runtime speculative n-gram with trained n-gram checkpoint tensors.
  Implement exact typed presets/component assembly and run real
  metadata-only then authorized actual payload/sidecar/checksum
  publication gates. DeepSeek V4.1 Flash and GLM5.3 Flash have an
  explicit NO PAYLOAD download hold; prepare metadata pipeline only.
```
Line 393
```markdown
- [ ] Extend the new bounded HF/GitHub Auxiliary-only --bundle to
  source-verified Diffusers model_index nested shard sets, ASR/TTS
  processors/codecs, NeMo archive streaming/extraction and
  release-specific recursive dependencies under one pin/manifest.
  Current --bundle is a user-selected subset and cannot claim a
  complete model/codec assembly, support auto-loading, or run without
  newly qualified source parser and license checks.
```
Line 401
```markdown
- [ ] Extend cloud profiles beyond the narrow qualified AWS FULL_OBJECT SHA256 object route: broader S3 partitions/compatible vendors/credentials/checksum algorithms, Azure latest/SAS/managed chains and per-object digest-map prefixes. Keep explicit version, caller-SHA and conditional FirstSeen contracts distinct; never infer immutable versions or trusted raw hashes from unqualified validators or multipart COMPOSITE checksums.
```
Line 402
```markdown
- [ ] Extend ModelScope only through separately qualified alias authority and redirect/CDN/mirror/credential profiles. Selected missing sizes now use exact pinned HEAD; no alias-to-commit authority was established from revision echoes, timestamps or file last-modified IDs. The current profile does not close broader parity or independently prove server revision/membership behavior.
```
Line 403
```markdown
- [ ] Measure and qualify native Xet fetch coalescing/chunk caching and any persistent native-prefix protocol. The current bounded per-intersection complete-signed-set reader has counted overfetch/refetch and no performance claim; native process interruption restarts a full transfer. Keep per-term/partial-xorb proof limits, fixed CAS scope and existing elapsed-time/HTTP-trailer boundaries explicit.
```
Line 404
```markdown
- [ ] Close remaining finite convenience/compatibility gaps: required sidecar/adapter/sparse-quant policy, bounded auxiliary/presets, mirror/endpoint/env precedence and gate/license diagnostics. Preserve explicit source authority/no silent numeric fallback and separate loader/runtime plans.
```
Line 406
```markdown
- [ ] Qualify any future v1 migration only after separate authorization and proven reader/process quiescence; current removal supports originally protected roots only.
```
Line 407
```markdown
- [ ] Extend cleanup only through separately qualified exact ownership/recovery protocols for dead retained staging/general orphans and any later eviction policy. Current exact-snapshot operation deliberately retains them and every stable lock inode.
```
Line 408
```markdown
- [ ] Any additional lazy/raw-path/mmap consumer must adopt managed descriptor/open ownership or remain externally quiescent during removal. Observed named cache charge is not a process-global final-close/physical-free-space attestation.
```
Line 409
```markdown
- [ ] Qualify additional filesystem pairs before extending the explicit allowlist. Different st_dev values alone do not prove independent backing objects for Btrfs subvolumes, overlay/FUSE or virtualized views; retain branch-specific root device/mount checks and complete inode/ancestry exclusion. No unsupported pair gains acceptance from generic mocks.
```
Line 410
```markdown
- [ ] Separately authorize any needed namespace-only hidden-bind/subvolume/overlay filesystem fixtures before mount operations. Real target-root/unselected inode aliases and hidden bind aliases in both directions remain NOT RUN; no host mounts, block devices, new privileges or live cache actions are implied. Current tests use already existing distinct filesystems only.
```
Line 411
```markdown
- [ ] Independently qualify any broader local layouts, renamed/unnamespaced roots, missing mount identities or new destination-root creation before exposing support. Keep explicit selection, retained descriptors, bounded topology work and existing cancellation/rollback limits; real import still needs user-selected source/repository/commit/files and copying authorization.
```
Line 412
```markdown
- [ ] Finish the finite provider/loader parity ledger beyond qualified HF/GitHub/HTTPS/OCI/GCS/versioned-S3/Azure/ModelScope and explicit local-HF import slices: remaining external-cache layouts/filesystems, additional model hubs, unversioned/broader S3/Azure/compatible profiles, native Xet and broader OCI profiles. Opaque serialization/plugin loaders remain separate runtime work.
```
Line 413
```markdown
- [ ] Continue explicit source/license authorization and trusted-digest versus first-seen provenance through additional providers/loaders; acquisition grants no license or loading support.
```
Line 417
```markdown
- [ ] ACQ-A12: complete the finite provider/loader parity inventory and independently qualify remaining supported paths.
```
Line 430
```markdown
- [ ] Each remaining provider phase requires focused API/CLI/protocol/auth/version/range/offline/fault gates, full frozen isolated check.sh, relevant source validation, actual source-integrity and documentation/dependency/root README checks before signing.
```
Line 434
```markdown
- [ ] Unsupported plans fail closed until qualified: unknown-length required/model-closure files, capped resumable transfers, unqualified external-cache layouts/filesystems and remaining cloud/OCI profiles, legacy-root removal and unmanaged-reader concurrent reclamation remain explicit above. Independent full HTTP trailer validation is unqualified under the documented decoder boundary, rather than a reason these payloads universally refuse. Independent component data grants no additional loader eligibility.
```
Line 435
```markdown
- [ ] Linux local-filesystem semantics are qualified first. HTTP cancellation obeys configured whole-request bounds; old retained attempts consume real quota and arbitrary same-UID mutation remains outside descriptor isolation.
```

#### [.agents/plans/model-execution/TODO.md](../../../plans/model-execution/TODO.md)

Line 81
```markdown
- [ ] Phase 3 (ROCm): replace whole reference row-wise/attention
  stages (normalization, gated activations, QK/rotary, attention) with mature
  native implementations where available. Re-profile actual V2 C8 and cached
  decode, share compatible independent rows, keep actual state/position
  semantics. Then amortize large dispatch regions using existing graph/actor
  ownership, including device-resident sampling. No scalar microtuning
  campaign or general speculative provider registry.
```
Line 88
```markdown
- [ ] Phase 4 (CUDA): connect existing owned cuBLAS/cuBLASLt provider to ordinary
  resident projection/compatible dense products, not just reference diagnostics.
  Preserve existing native tensor-core/CUTLASS primitives; resolve fused lane
  divergence, and use FlashAttention/FlashInfer where appropriate. Benchmark
  actual correctness and C1/C8 on physical CUDA before wider selection.
```
Line 93
```markdown
- [ ] Phase 5 (Vulkan): evaluate reusable mature ggml Vulkan cooperative-matrix GEMM
  kernels (`VK_KHR_cooperative_matrix`, vendor cooperative-matrix2 where
  supported) under existing owned command/buffer lifecycle. There is no single
  portable cuBLAS-equivalent library; inspect actual BF16/FP32 capability,
  licensing, layouts and integration cost before selecting. Keep scalar and
  existing shader primitives. Do not silently cast or adopt a second engine.
```
Line 99
```markdown
- [ ] Phase 3 (ROCm): restore a current matched vLLM comparison when its pinned local closure is
  available. No new download or unrelated dependency repin just for evidence.
```
Line 674
```markdown
- [ ] Establish independent large-CUDA distribution/state accuracy (session task44)
  under its declared numerical contract. Three matching IDs/112 finite domains
  and CPU-logit NMSE0.124241/0.090048/0.043837 are diagnostic, not a post-hoc
  tolerance grant. Preserve exact small-model references and original failures.
  The existing large composition diagnostic now reuses the independently accepted
  source-call archive reader to measure full-vocabulary and all112 state-domain
  cross-profile error together; CUDA Conv3 is compared explicitly with the retained
  history tail of original Conv4, while recurrent/KV retain their logical mappings.
  Results remain `same_contract_reference=false`/`full_reference_acceptance=false`:
  no27B CUDA-contract oracle exists on l5, and the retained22,126,120,608B original
  archive needed for the physical rerun is no longer present on this host.
```
Line 747
```markdown
- [ ] Localize ROCm2B C4 warmup and C16/32/64 warmup/timed divergence (task39),
  without repinning expected IDs or attributing an unlocalized failure to kernels.
```
Line 749
```markdown
- [~] Close ordinary27B HIP HTTP504 and populated1K/2K references/serving (task11).
  The historical504 still predates resident75GiB routing, but the20 Nov exact-current
  liveness rerun is now blocked before HIP allocation by the X2 runtime closure, not by
  ZeroGravity serving: both installed clr7.2.4 roots require an LLVM22 library needing
  GLIBC_2.44 while the locked dev shell is glibc2.42. Exact `HIP_PATH/ROCM_PATH` does
  not bridge that ABI mismatch. The temporary reference-free HTTP probe compiled under
  the accepted opt3/codegen16/non-LTO test profile and private child-net isolation was
  accepted, but runtime loading refused before GPU allocation. X2 stayed at the exact
 274,448,384B/0% baseline and was restored to `b599db3`; probe/bundle removed. Repair
  the X2 ROCm environment separately before another27B/ROCm2B run. Update24Nov:
  process-local compatible loader restores actual ROCm SDK execution for all three
  models; see CURRENT_HANDOFF and CURRENT_BASELINE. HTTP/populated context
  qualification and missing approved 66-call/1K/2K references remain separate.
  R10 audit is complete and mixed; R11 remains staged/unlaunched. Review its older
  binary/budget before any fresh successor. Both context captures remain interrupted;
  the waived12GiB host-available threshold is not a current blocker.
```
Line 765
```markdown
- [ ] Continue genuine shared inter-session batching beyond current B8 decode/chunked
  prefill cohorts. Aligned prompt chunks up to the model's admitted chunk size share
  projection GEMMs while retaining private roots; B8 decode reuses the qualified B4
  stateful kernels as two groups. Dynamic grouping remains open, but do **not**
  resurrect the rejected global-active/native-B16 experiment as the next step: a
  same-path0.8B B16 measurement was slightly worse than two B8 groups
  (78.389 vs79.380 tok/s), while2B B16 regressed catastrophically (~44.9s/~42.0s
  warm waves). `MAX_ACTIVE_PER_WORKER=8` and native4|8 therefore remain deliberate
  until a materially different architecture/measurement justifies revisiting them.
  Bounded queueing already handles larger offered populations without widening the
  resident/native ceiling: same non-LTO2B47+3 run stayed exact/native-width8 at
  offered8/16/32 with66.24/68.10/69.06 output tok/s respectively;16 and32 are
  simply two/four queued B8 groups, not hidden B16/B32 execution.
  **21 Nov mixed-prefill grouping candidate rejected.** Current source already admits
  reduction-compatible mixed prompt chunks (for example48/49) into one native B8 and
  shares projection/GDN work, but FlashAttention only batches consecutive equal-row B4
  groups. A temporary source-neutral experiment kept scheduler/fairness/publication
  order unchanged, stably clustered only the private physical lanes by prompt-row count,
  restored logical session/readback order before publication, and let the existing B4
  attention kernel consume every equal-row quartet with per-lane fallback for leftovers.
  It added no GPU allocation or kernel. The exact public-SDK interleaved
  [49,48,49,48,49,48,49,48] +3-output cell remained singleton-exact and native width8,
  but matched opt1/codegen64/non-LTO measured299.985ms on unchanged source versus
  324.231ms and313.585ms with the candidate (~8.1% and~4.5% slower). The Qwen-specific
  wiring/probe was removed, but the allocation-free lane regroup/equal-group primitive is
  retained in `performance_candidates::LaneRegroupPlan` for Qwen2B/27B, Gemma4 and other
  shapes. Dynamic grouping remains open; do not select this candidate for the measured
  .8B cell, but do not treat that loss as a global-model rejection. Move next to the admitted populated-context
  ladder on L5:4K first, then8K/longer-fit cells, reusing the existing64-row contract.
```
Line 794
```markdown
- [ ] Optimize measured CUDA2B/HIP hot paths and run controlled comparisons after
  relevant correctness. Existing short eager/direct-API rates are not general
  HTTP/context/graph performance or proof of vLLM superiority.
```
Line 1247
```markdown
- [ ] Resolve ROCm2B batch-dependent output mismatch. Retained
  `qwen-rocm-benchmark-3gteresx/vllm-2b-summary-r1.json` confirms C4 warmup
  wave0/request_index3 differs, despite0/8 timed mismatches. C16/C32/C64 have
  2/32,2/64,6/128 timed mismatches, plus1/1/3 warmup mismatches. Expected
  [95726,26516,220], actual[95726,98019,271]. Warmup failures count; earlier
  “C1/C4/C8 match” shorthand was incorrect. Original summaries/logs unchanged.
  Failed run/source bytes/shutdown/original retirement retained. Cause unlocalized;
  not established as a ROCm kernel bug. Do not repin expected IDs or count these
  cells as accepted matched speedups.
```
Line 1295
```markdown
- [ ] Complete actual27B ordinary HIP/SDK/serve, not the finite two-position route.
  Authenticated `Qwen/Qwen3.8-27B` geometry now drives the same ordinary template:
  64layers,112domains, untied head,851text roles/18shards. Finite CUDA profiles
  remain closed; source geometry grants no execution or numerical acceptance.
```
Line 1299
```markdown
- [ ] Qualify bounded weight streaming and source/physical final readers.
  Whole-source BF16 storage is priced before upload; use existing source-page
  transport when resident weights plus workspace/roots/native owners exceed the
  default24GiB total including4GiB context. Explicit residency uses the separately
  admitted75GiB total; host ledger remains16GiB. Original
  source extent is separate from resident allocation; no float kernels changed.
```
Line 1305
```markdown
- [ ] Independently audit the original CPU capture before native comparison.
  Existing approved source/image,66 genuine calls/two repeats, full64layers,
  fresh47/48/49/50 and uniform/ragged512→514. Capture completed:66 calls,
  19848 records,22126120608 raw bytes; contemporaneous foreground/group/container/
  EOF retirement recorded before owner receipt. Independent audit now passes
  all6 cases/6533182464 float words/851 roles, full digests, natural feedback and
  repeats. Accepted manifest`f226ad21`; raw`d9690f46`. No HIP parity, serving or
  CUDA-oracle claim follows. Accepted archive staged on x2 with full stream hashes.
  NativeR4 observed child exited0:66calls/6533182464 exact words, full vocabulary,
  natural feedback, independent roots and source/native final readers independently
  audited in `native-observed-reviewed-r4.json`. The supervisor then failed its
  stale descriptor-proxy PID/executable guard, before x2 rebooted. Observer-free
  never started; original terminal/results are absent. Preserve this failed
  campaign and limited observed acceptance; no full-R4/serving acceptance.
  Observer-free-only continuation keeps frozenR3/references; no observed rerun.
  Fresh guard pins boot/PID/starttime/executable without changing device/KFD/busy
  or12GiB checks. R6 staged but superseded unexecuted after
  review: mainPID0 did not ensure descendant retirement; post-start errors could
  skip watcher attachment. Watch`566a9940` cancelled. R7 reviewed/fixed/staged;
  pure/output controls and four stubbed-OS failure injections pass: launch
  timeout, receipt failure, transient status and interrupted wait. Observation
  survives these errors; signals stop only the exact owned invocation; attempted/
  indeterminate scopes are not labelled unrun. R7 manifest`730bcdeb`; watch
  `e89ad3c8` succeeded. Fresh guards/pins/unit/path checks passed with13650759680B
  available. Observer-free R7 launched2026-11-05T12:41:41Z, invocation
  `a31ca21457a24796ad21fb1ad0e3798e`. Only `state-parity`, unchangedR3/reference.
  Original terminal2026-11-05T14:37:14Z proves nonce/invocation, absent owned
  cgroup/KFD[]/busy0 and no supervision errors. Independent
  `native-state-reviewed-r7.json` passes all66calls/3137737728 state-logit words,
  611450880 KV-tail words, independent roots/natural feedback/final owners.
  Job2666 completed; monitor2667 stopped after retrieval/audit. R4 supervisor
  failure and missing original terminal remain; no full-R4 acceptance. Do not
  rerun observed numerics, duplicate launch/restage R7 or revive R6.
```
Line 1338
```markdown
- [ ] Run actual-source admission, full-vocabulary/state parity, observer-free
  execution, cancellation/replay/final-reader and ordinary serving checks; then
  the complete assembled gate. Host tests/strict feature checks pass15 tests,
  including retained finite-source boundaries and exact managed manifest.
  Two earlier host failures (stale helper argument/new frontier assertion) are
  retained and corrected; call-free frontier stays0, runtime calls own extents.
  Evidence: XDG state `qwen-ordinary-large-rHMls4mk`; implementation integrated
  by`4f1e827`, with HTTP/context exceptions preserved above.
```
Line 1346
```markdown
- [ ] Finish additive BF16/F32 GDN source storage qualification. Canonical host
  and x2 hostR2 exposed the same exact-type refusal: all48 original large-source
  `A_log` and GDN norm tensors are BF16; small-source F32 remains required.
  Shared CPU-source GDN descriptors now accept both independently, retaining
  original dtype/bytes and exact widening through existing upload; CUDA's F32
  contract stays closed. Model-source validation still requires its pinned types.
  Shared descriptor/ordinary-plan/storage regressions and strict checks pass;
  R7 release diagnostics/SDK built, but actual-source final-reader test failed
  on the tokenizer's old single-source pin. R6's test-helper type error remains.
  Tokenizer JSON differs only by seven added-token entries (33 total; max21B):
  source-specific BPE/automata accounting now shares the same authenticated
  NFC/Split/ByteLevel machinery and global owner; original26-token pricing stays.
  R9 assembled validation passes:22 tokenizer plus8 owner-accounting tests per
  exact source, strict HIP/CUDA consumers, release diagnostics/SDK and actual27B
  canonical source/plan/tokenizer/final-reader test. Small-source pricing stays
  unchanged; R8's incorrect special-token test expectation remains as a failure.
  Canonical514/active2 plan streams53786705920B original weights; host14720655712B,
  physical device15439853568B including4GiB context; estimates, not reservations.
  Repaired binariesR2 frozen unqualified. x2 host-capacityR3 passes all28 cells:
  contexts512/1K/2K active1/2/4/8 admitted as estimates;4K–32K refused under the
  original host/device caps. Source recheck and exact-invocation idle retirement
  pass. Frozen binariesR1 remain unqualified and predate both repairs.
  x2 hostR1 failed before source IO on noclobber lock opening; R2 source refusal
  retired its exact invocation/cgroup with KFD empty; both were host-only.
  Independent1K/2K original capture was interrupted by SIGTERM, child137; owned
  foreground/group/container/EOF retirement is recorded. Partial archive remains
  unqualified:104calls/3888records/all104 digests were the target, not a result.
  Host-private successorR2 preserved byte-identical inputs and R1's missing
  original-name absence evidence; it also received SIGTERM/child137, after11/104
  logged calls. Cleanup recorded; both partial archives remain unqualified.
  No active capture or accepted populated-context reference. A successor requires
  fresh identity and reviewed supervision. Shared scopes preserve small-model
  1K–16K and add large1K/2K schedules. R10 passes19 host reader controls/strict
  checks and release assembly; frozenR3 production bytes equal accepted hostR2.
  Capacity/refusal and reader preparation do not qualify actual contexts.
  Sequential C1 HTTP JSON/SSE/disconnect/replay coverage is authored separately
  from concurrency; existing population scopes stay unchanged. R11 stopped on
  a test-only constant-assert lint; runtime guard corrected. R12 strict/release
  assembly passes (1 host test,8 physical scopes ignored); SDK-onlyR4 frozen.
  Only HTTP qualification support differs from frozenR3; production and native
  example bytes are unchanged. No new HTTP physical acceptance.
  R5 lifecycle/SDK/sequential-HTTP campaign and terminal retrieval/audit are
  prepared only:13 fresh scopes. Its original full-R4 gate cannot pass after
  interruption. Successor R8 consumes limited observedR4 + accepted observer-freeR7
  honestly; same nativeR3/SDK-onlyR4 and deadlines/limits. Exact-owned supervisor
  failure controls and attempted/indeterminate/unrun runner controls pass;
  manifest`e8a35f90`, never staged/launched. Review found inter-case descendant,
  signal-handler lock and unit-name signal races. R8 preserved; R9 preparation
  adds case-cgroup checks, lock-free flags and pidfd-bound cancellation. Eleven
  ownership/four supervision controls pass; independent review found no launch
  blocker. Fresh exact guard/pins/paths passed; R9 exclusively staged and launched
  once2026-11-05T16:20:39Z, invocation`26c8c471c5f44b63896052bae63d596e`,
  nonce`9753bbec952d432abcf9562a33ddf8c8`; manifest`05e6cd11`, supervisor2729,
  monitor2730. SDK-complete/disconnect and healthy/session-known/snapshot-known/
  pending-known/readback-known/snapshot-readback-known exited0 with pass markers.
  HTTP-sequential failed101/HTTP504 at `qwen_hip_http.rs:98`, unchanged180s deadline;
  303.74s is cell duration. Stable live snapshot binds exact invocation and the
  HTTP after-boundary runner-only cgroup/KFD[]/busy0. All13 scopes then completed;
  independent retrieval/audit verifies12 semantic scopes plus HTTP101/504,
  authentic original retirement and no supervision errors.52 ordered case events/
  26 runner-only boundaries checked; indeterminate/unrun empty. Disposition:
  `ordinary-semantic-disposition-r9.json`. Original auditor's clean-supervision
  predicate also required semantic process success; supplemental disposition
  separates successful retirement from HTTP failure without changing old bytes.
  Staging log's inherited uppercase R8 labels are stale; filenames/hashes are R9.
  Never manufacture R4 terminal evidence. Retained-service bytes include state/
  scratch; do not confuse them with weight residency.
  Main now implements shared strided projection output/grouped partial windows
  for the concrete HTTP failure. Float operations/reductions/BF16, page/full-K,
  owners/cancellation and budgets are unchanged; all direct/prepared callers
  updated. Eight host mapping/status/scratch/extent controls and strict HIP/CUDA/
  Vulkan consumers and corrected R14 release assembly pass. Preserve R13's
  test-only integer-inference failure. FrozenR5 executed in R10: all15 scopes
  attempted,14 exited0 and HTTP101/504 retained. Logs report66 observed plus66
  observer-free calls, zero mismatches; independent retrieval/audit remains open.
  Original terminal records retirement for invocation`6448edba84244c1b9eb339908a7a2618`,
  nonce`42cfc1bc2aa8407ba8b1ceb07143254c`, owned cgroup absent/KFD[]/busy0;
  output errors include `BrokenPipeError(32, 'Broken pipe')`. No clean-supervision,
  whole-campaign or numerical acceptance before independent disposition.
  R10 is finished, not live; never restage/relaunch or overwrite its artifacts.
  Grouping did not resolve HTTP504; localize measured latency without changing
  deadlines or budgets. Row grouping is not cross-session native batching.
  No measured speedup, populated-context acceptance, current full gate or signature.
  Owner requires shared, additive capabilities—not per-model forks.
```
Line 1430
```markdown
- [ ] Complete independent CUDA references on l5; Main owns implementation and
  execution, no new or resumed subagents. Authenticate runtime/provider/source/kernel identities; fresh
  captures do not replace missing legacy executable authority.
  XDG run `qwen-cuda-regeneration-tDW0EJ1I`: exact RTX3060 UUID/SM86, driver595.91.07;
  original retained image passed a CUDA tensor probe. Runtime-addressable memory
  is6088359936B, distinct from physical6GiB; initial equality assertion failed and
  is retained. Upstream vLLM image then failed LLM import on CUDA13 torchcodec.
  Existing CPU-codec image`f57d77f5` (no installation/download) runs both0.8B/2B:
  two actual47-token greedy requests/model produce `[264,264,264]`; source hashes/
  identities before/after and original foreground/group/container/EOF inspected.
  Earlier controller mount exposed guest-writable CID/receipts; review limitation
  retained with supplemental current-name absence, never replacement receipts.
  New ownerR4 mounts only payload/cache, keeps control files host-private and
  independently checks the original container name after cleanup.
  Torch2.13/cu129, vLLM0.31, Transformers5.17, Triton3.7.1; eager/V2/FA2/Triton-GDN.
  Full-vocabulary R1 refused callable serialization; R2's FP32-only assertion
  rejected native BF16. Deferred async exception reporting masked that first
  error as uncleared pending state, not a proven hook bypass/forward overlap.
  R3 snapshots public `compute_logits` native returns and actual input buffers,
  defers CPU drain, returns the same object and exactly restores hooks/methods.
  No head dtype, arithmetic, async or serialization-security changes. Three
  CPU-only controls pass; both models'48calls/16requests independently audited:
  fresh47–50 uniform/alphabet, two repeats, genuine feedback, all248320 vocabulary
  words/call,11919360BF16 words/23838720rawB per model; exact repeats/source pins/
  foreground-group-container-EOF retirement. Raw08`36350f39`,2b`f0b70f7a`;
  `full-vocabulary-{08,2b}-reviewed-r3.json` are discovery-only acceptance.
  Both genuinely unobserved16-request runs independently match public outputs
  and termination, with exact source/options/retirement verified:
  `unobserved-{08,2b}-reviewed-r1.json`. No plain full-vocabulary/state-bit claim.
  Bounded async transport passes host and independent actual-CUDA native-bit/
  stride/mutation controls:40MiB GPU arena +24MiB minimal snapshots,128MiB pinned
  host; nonblocking producer, independent GPU/host retirement. Both expanded
  captures completed and retired; `expanded-{08,2b}-reviewed-r1.json` audit every
  archived byte (5925722312 /10564249800B), all24 original layer/deferred-add
  boundaries and4032 physical state snapshots/model. Captured valid prefixes
  preserve continuity/repeat bits; live views are disjoint. All320 original text
  parameters associate with actual loaded packing/casts, and parameters/buffers
  match before/after. This producer casts18 original F32 GDN norms/model to BF16;
  native source contracts unchanged. Full vocabulary equals R3, public output/
  termination equals unobserved runs. These expanded captures are not full-reference
  passes: they omit actual context slot mapping, owner-boundary mutable metadata
  and classification inputs; consumer successors below extend that coverage.
  Constructor buffers are not independently regenerated.
  KV layout is head×token×(K256|V256), not a leading K/V axis. Fresh Mamba backing
  is invalid history, not assumed zero. Producer/native CUDA use history3;
  CPU/HIP history4 is separate. Slab padding/plain-internal invariance remain
  unclaimed. At this expanded-capture stage CUPTI was inspected only; later
  standalone lineage diagnostics below do not grant model-wide ABI, native CUDA,
  matched performance or later roadmap acceptance. R1 review found incomplete
  chunk-storage attribution, metadata-reference provenance and lifecycle order,
  not capture corruption. R2 strengthens all three; both actual metadata archives
  and9 adversarial controls pass; both full R2 audits passed. Review then found
  inventory subview order was not linked to archive logical offsets. R3 fixes
  that link and rejects a coordinated descriptor/inventory swap: both metadata
  archives and10 adversaries pass. `expanded-{08,2b}-reviewed-r3.json` rehash both
  unchanged native/vocabulary archives, bind792/1334 chunks and explicitly reuse
  pinned R2 byte/layer/source checks. R1/R2 remain immutable; current scoped
  acceptance is R3, not exhaustive effective-state/reference/native closure.
  Read-only R3 review found no remaining concrete order hole; not reexecution.
  Actual-consumer observer captures KV/context mapping, conv/recurrent arguments,
  gather/mask/scatter and classification CPU/GPU inputs;12 real-Torch CPU controls
  pass. 08 consumerR2 completed48calls/37848records/6873374472B with original
  foreground/group/container/name/EOF retirement; vocabulary/public outputs match.
  Independent08 consumer auditR3 now passes all48 calls/8432 events, actual
  classification/counters/mappings, conv mutation and gather/mask/chunk/scatter
  bytes/order. Earlier audits wrongly treated padded GPU schedules as active CPU
  lists and prompt progress as total decode progress. Source-derived corrections
  check full padded allocations/roles, not weakened expectations;19 adversaries
  pass. `consumer-08-reviewed-r3.json`; failed auditors/logs remain immutable.
  2B consumerR2 failed at step28 after9 public requests; partial5987762129B and
  original cleanup retained. R3 removed duplicate chunk-return copying but failed
  at step1. Both original tracebacks identify host-ring admission, not GPU or
  record-budget exhaustion. Neither failure has a complete archive/contemporaneous
  GPU-after receipt; later idle observations never backfill those omissions.
  GPU retirement was already independent of disk work. Corrected transport splits
  GPU snapshot admission from coordinator-owned host admission/copy; host leases
  retire after raw consumption, record credits after bounded manifest writes.
  Drain acknowledges both GPU and exact host retirement. First failure is latched
  before diagnostics; uncertainty fences/quarantines before logging and survives
  query/close races. No producer waits, async/options/cap changes or extra temporaries.
  Fresh2B R4 completed48calls/38102records/11209912072B; all original foreground/
  group/container/name/EOF retirement independently verified, GPU before/after41MiB.
  Full audit verifies source bytes, all24 layers/4032 states/8432 consumer events,
  exact vocabulary/public outputs, masks/conv/scatter and all transport frontiers.
  `consumer-2b-reviewed-r4.json`;288 real scatter links plus7 adversaries pass.
  GPU transport peak11034368B, host90827008B; final used/padding/pending0, no
  failure/unknown/quarantine. Limits remain40MiB GPU+24MiB minimal/128MiB host.
  Transport controls:24 host scopes/20000 allocator operations/600records;
  actual CUDA9 native-bit/stride/mutation records and3 stalled-writer records.
  Latest `tensor-archive-r6.py` / `expanded-consumer-observation-r7.py` fixes a
  subsequent minimal-error publication race with deterministic interleaving and
  callback-fallback controls. Successful GPU/producer paths are byte-identical;
  reuse physical success evidence explicitly, no model recapture or physical
  uncertainty claim for that delta. Original clean R4 capture remains unchanged.
  `consumer-boundaries-reviewed-r5.json` binds both scoped audits and controls.
  Raw K/V candidateR8 and audit bodyR4 now observe actual entry arguments and
  compare logical page mutation through the existing transport. Both actual
  layouts/24 adversaries and original-once/same-return wrapper controls pass;
  no new model execution, backing-padding or complete effective-readset acceptance.
  Native callback recorder/offline typed lineage/checked ELF decoder assembled
  separately as qualification support. Runtime-compatible build replaces the
  failed host-libc probe; all failed bytes/logs stay. R3 repairs rejected nested
  calls incorrectly popping outer frames;15 native host scopes/400 concurrent
  calls/eight wire adversaries pass. No callback CUDA/GIL/file IO/capacity waits.
  Standalone RTX3060 R3 independently verifies13 primitive cases/launches, three
  public-edge-associated executable images,5544 callback records, original
  foreground/group/container/name/EOF retirement and no inter-case synchronization
  in its driver trace. Cubin-derived extents match eight successful parameter
  queries plus three terminal invalid-index responses;34 metadata/eight query
  adversaries pass. `cuda-parameter-lineage-reviewed-r4.json`. Original CUDA-info
  metadata has two explicitly checked link formats; retain R1's decoder refusal.
  Earlier R2 control staging waits and unload-fixture failure remain recorded.
  Independent constructor regeneration now passes for both source configs:
  `constructors-lineage-reviewed-r3.json`,268435488 fresh original CUDA bytes,
  all30 named buffers/model before/after (25 unique,5 aliases/phase), complete
  fresh archive/source/config and original retirement. Accepted consumer raw-byte
  audits explicitly reused; no observed tensor bytes supplied as constructor input.
  Its24 launches/10 images have typed lineage, but **zero captured arguments**:
  producer-version129 was unsupported. These24 ENTRY gaps are permanent for R3.
  Earlier constructor R1 missing-config-context and R2 enum-check failures stay;
  both precede kernels and lack contemporaneous GPU-after receipts.
  Native argument recorder `cuda-lineage-r6/`, approved-runtime buildR5, now
  supports witnessed123/128/129 metadata, live typed handles, declared host extents,
  packed extra/Ex attributes and explicit unmarked threads.32 native scopes,
  400 concurrent calls,14 actual schemas,166 malformed metadata cases and8 wire
  adversaries pass on CPU; source/binary pins and original retirement inspected.
  Binary`22a8dcaa2bc33f6e96a5bb141c4f60a0631b3ff96999a78d682f9730b8309f5f`.
  Initial native parser refusal remains. No GPU/model run of the new recorder,
  worker bootstrap/event attribution integration or actual GPU argument acceptance.
  Candidate `argument-wire-r1.py` still points to R5 readers; prepare/test an
  explicit successor, not an in-place rewrite of executed capture/audit inputs.
  Paused here by owner; no next campaign launched. Resume combined model-wide
  argument/image observation, effective-state read/write and recurrent-axis proof,
  then native CUDA/serving. Native CUDA history3 already exists; do not impose
  CPU/HIP history4. No aggregate-field/model-ABI/full-reference/native acceptance.
  No retained package found in the inspected readable local/remote scopes;
  five local container housekeeping paths denied.
  Exact2B cubin and original FLA/causal-conv/FlashAttention qualification remain
  unavailable. No CPU substitution or source repin; accepted new discovery is
  not full CUDA reference or legacy-authority acceptance.
```
Line 1573
```markdown
- [ ] Extend populated contexts beyond accepted0.8B/2B HIP scopes to remaining
  CUDA/general27B routes; retain full-logit/state truth, cancellation and physical
  ownership at actual extents. The older32K refusal was a pre-streaming capacity result;
  current public2B32K load is admitted; execution is now localized to a reproducible
  >600s first-response performance boundary rather than an indeterminate external kill.
```
Line 1578
```markdown
- [ ] Extend/qualify serving concurrency through C1..C64 and general27B/CUDA;
  preserve missing-source/kernel/runtime refusals. Offered C64/active≤8 singleton
  execution is only a baseline, not native-batch acceptance.
```
Line 1581
```markdown
- [ ] Measure matched vLLM workloads as each implemented path passes its relevant
  correctness/capacity checks; do not wait for the whole roadmap or batching.
  Match workload/settings/concurrency, report losses and limits. Unqualified
  experiments stay exploratory; no superiority claim without matched measurements.
```
Line 1588
```markdown
- [ ] Owner requirement: independently configure queue depth, active admission,
  batch members and per-step token budget; enable genuine continuous batching,
  including all eligible admitted work when it fits. Remove the universal
  eight-session/singleton policy ceiling, not physical/source/kernel safeguards.
  Reuse shared cohorts, original flights/roots and the arbiter. Cross-session
  kernels/state mappings and partial cancellation must work before promotion;
  no metadata-only batching or silent relabeling of serial work. This is queued,
  not part of the current populated-context correctness implementation.
```
Line 1606
```markdown
- [ ] Owner30Oct explicitly resumes Qwen ROCm (HIP) on `pvl-x2` independently
  of wider CUDA reference gaps; approved2B/9B/27B model downloads into canonical
  XDG cache are allowed if needed. No subagents, source substitutions, SDK
  downloads or device-privilege changes. Current27B finite source/natural reports
  pass exact full64/fullV/all112-state with supervised exit/retirement in signed
  `825ade8`. Ordinary production/serving and general27B contexts remain open;
  bounded small-model HIP results follow below.
```
Line 1613
```markdown
- [ ] Implement ordinary HIP through shared operators/physical owners, not a
  backend flag on the CUDA plan. Declare actual numerical/storage contracts;
  generalize real model geometry beyond24 layers/42 domains for27B. Preserve
  source-priced admission, independent roots, flights and physical retirement.
```
Line 1620
```markdown
- [ ] Generalize actual geometry/backend execution for27B. Finite27B still
  pins2 positions/112 domains; it is not the ordinary small-model source path.
```
Line 1646
```markdown
- [ ] Qualify `.8B` then `2B` full model, cached continuation, faults, shutdown
  and exact resource fit before enabling an ordinary serving route. Long-context,
  CPU, HIP and Vulkan cells remain independent gates.
```
Line 1652
```markdown
- [~] Every existing/future registry target follows the shared
  [correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md): declared
  per-op accuracy, pinned independent task/model quality, separate determinism
  and exact source/state/physical ownership. Registry metadata is no execution
  or model-access authorization; unsupported adapters remain unqualified.
```
Line 1657
```markdown
- [ ] Implement/qualify missing full-model/context/backend cells, beginning
  .8B47–50 then genuine long context on CPU/CUDA/ROCm/Vulkan. ROOT coordinates
  exclusively GPT-6.1 Sol xhigh lanes. Older Pi/Astra assignments and performance
  sequence below are superseded. The later30Oct mission resumes independent ROCm
  and correctness-gated timing; older blanket deferrals below are historical.
```
Line 1686
```markdown
- [~] Three passes executed on pvl-x2.
  Root causes of passes 1-2 fixed and verified on hardware
  (`06b89da` E0308, `c217c35` V parents, `e6ab074` census,
  `3941a3c` Gemma envelope). Pass 3: builds/admins/binds all PASS;
  h-known-qwen-reload + h-qwen-final-reader-unknown PASS (full
  semantic closures); three real failures preserved
  (h-gemma-feedback-unknown: session-state identity/policy/fence
  assert + `scope closes only between completed proposals`;
  g-resident: parity row-upload fixture contract vs legitimate PLE
  row dedup; v-resident: adapter validator requires a false-permit
  field the producer never emits — physical case itself passed);
  19 cases stopped as dependents. No product defect established
  (qualification-gated paths).
```
Line 1702
```markdown
- [~] Qwen natural2-position independent original comparison and Gemma learned
  PLE row-hit/H2D/full-state scope, retaining existing quotas/owners. ROOT reviewed
  Astra's complete next-unit design; two isolated Pi implementation/controller
  preparation lanes active, no GPU/reference execution before review. Qwen old
  teacher capture requires independently verified original fullV/prior/source
  join; otherwise fresh natural reference. Gemma reuses its genuine natural
  matrix and adds an actual-hit full35/fullV comparison plus final-owner scopes.
  No new public
  serving, source21 x2 artifact, general-fit or speed grant from source20 fixture.
```
Line 1711
```markdown
- [ ] Gemma PLE twofixture source draft and prepared controller need corrective
  review before merge/physical work. ROOT finds diagnosticD2H exactly1B gate
  instead of positive and regressed dataFD/bounds. Original valid source20
  math/lifetime results unchanged; new all-hit/final-reader scope unexecuted.
```
Line 1719
```markdown
- [ ] Close isolated source113 as one checked model unit, then actual x2 source/
  state/fault/lifetime qualification: Qwen full64/all112, Gemma resident20/all35/
  fullV/all15KV and observer-free natural feedback. Grouped isolated CPU/strict
  checks PASS:5strict configurations,907CPU library tests/2comparators,46explicitly
  ignored cases. Exact source113/P1/P2 and original400v4 base remain unchanged;
  contextual410 continuous/compiler reconciliation is reviewed and affected
  strict/166boundary/7compiler-owner checks pass with all jobs closed;21physical
  cases explicitly ignored. Later RMS3/source6 excluded. Gemma's finite actual
  Resident20 and Qwen full64/armed-producer fault results follow below; Qwen's
  final Pending/Snapshot reader fault coverage is now closed on frozen469 below.
  Keep current C8 assembly separate.
```
Line 1730
```markdown
- [ ] Reconcile frozen models113/P1 hooks and Gemma final-feedback fix with current
  shared CUDA readiness source, preserve arithmetic/backend boundaries, perform
  affected assembled checks and final complete gate before model merge acceptance.
```
Line 1733
```markdown
- [ ] Qwen27: qualify natural and temporal decode/prefill, residency/admitted
  prefetch, packed projections, eligible optimized GEMM/attention/recurrent GDN,
  hybrid prefix checkpoints and serving through shared engine primitives.
  Current native route requires streamed weights and finite teacherfrontiers0/1;
  shared64-lane CPU-order BF16 dot is not TensorCore/BLAS. Preserve source/cast/
  reduction profiles rather than inheriting small-model CUDA permits.
```
Line 1739
```markdown
- [ ] Gemma E2B final-reader ownership: source466 review finds Session/Snapshot
  drop `loaded` before final committed feedback's independent12-byte Output
  lease. Native/modules/managed-source guard can retire before a true final
  feedback release refusal. Pending already has safe ordering. Isolated Sol
  fix+fixture unit authorized: place `loaded` after inner+feedback; Session/
  Snapshot × healthy/exact final Output-lease refusal, Weak-only diagnostics and
  original actual service/native/source/quarantine owners. Preserve frozen466,
  completed Qwen P1 and readiness sources. Frozen469 ten-path fix+fixture passes
  grouped6control/4probe/all-target strict checks; independent Sol review and ROOT
  complete source/control/cost/archive review pass. ROOT authorized one bounded
  fresh admin/offlinebuild/four-case unit. Admin33537/offline GPU-free build73520
  CLOSED0; first Session-known28952 FAILED_CLOSED at semantic verifier's exact
  `device_with_six_roots_bytes` formula after native child exited0. Actual groups/
  one-reap/fullEOF/source35FD/cache-parent closure healthy. ROOT and independent
  Sol identify verifier-only omission: greedy12336B+six256B alignment guards
  missing from both exact expected totals; production sums/caps are correct.
  Corrected local verifier6controls PASS; new saved Session-known revalidation
  PASS without GPU replay, original FAILED receipts unchanged. ROOT reviewed
  full225line local collector delta/17pins and authorized remaining3 serial
  native cases, exact-known-error-only/source35/cache/binary/originalowner
  closure required. All4actual scopes now close with corrected local acceptance;
  ROOT independently verifies every report/source/cache/original+reader owner.
  Known:184→0modules/sourcecloseOK/model0/context4GiBdevice+2GiBhost. Fault:
  actual12Bfinalreader refusal precedes native retirement,184modules/617handles
  retained/full20GiBfenced/sourceclose refused. Every full35/30planes/fullV/
  one natural commit; original failed remote collectors and SSH1 remain explicit.
  No Session replay/Rust rebuild/serving or performance grant. Existing source466
  cache reused with only actual publication/activity locks writable; no second
  10GB import. Current11+118path isolated combined8package/alltarget strict and
  189CPU PASS/33explicitphysicalignored; original source/owner/EOF closures pass,
  first controller-only compilerfile cap failure preserved. Current12 differs
  only by test-fixture rustfmt outside118. ROOT now adopted models118 plus the
  source-bound2B cachedB4 unit together:173selected/172effective/46new paths,
  fresh mtimes, original README/lock and all unrelated source preserved. Current13
  has1629full files/492selected; combined strict/20sharedCPU/5ABI-source controls/
  authentic2B CPU inventory/reopen pass. Original excluded-vendor Cargo refusals
  remain failed, not executed vendor-test evidence. Optimized13 CLOSED0 and all
  original19physical scopes/healthy2Btrajectory PASS; original2B same-prior30calls/
  8112sections/fullstate/fullV exact. New2B fault global-vs-flight count mismatch
  is diagnosed; fixture-only15 correction builds, preserving every graph/source/
  fence guard. Current assembled phase and final
  assembled gate still required. Prior.8B measured checkpoint remains source11/12.
  Combined assembly results.
  Four-case report.
  Independent source evidence.
```
Line 1784
```markdown
- [ ] Gemma E2B/E4B: dependency-based shared-tail fast prefill, PLE row reuse,
  optimized packed projections and eligible attention, physical SWA reclamation.
  E2B15owners/20shared tail exists; E4B needs24/18 and a new functional route.
  Optional vLLM fast prefill is off by default, not a universal baseline feature.
```
Line 1788
```markdown
- [ ] Add functional Gemma E4B and12B routes;12B uses Unified geometry/MM mapping,
  no PLE/shared tail. Extend source/profile contracts before learned qualification.
```
Line 1790
```markdown
- [ ] Gemma26B-A4B: learned router/grouped experts/dense+expert composition, then
  admitted expert sharing/hotsets/EP. Gemma31B is dense; qualify its learned dense
  path separately. Reuse the existing single raw K projection for configured
  K=V layers, preserving distinct K/V transforms and state. Select the exact
  optimized-router tie/reduction/scale profile; full-softmax fallback is not an
  identical floating-point schedule. Geometry/analytic contracts alone do not
  implement either learned route.
```
Line 1797
```markdown
- [ ] Both families: shared continuous serving/temporal work, paged KV/COW,
  full-domain compatible prefix intersection and graph/capture ownership after
  actual source qualification. Shared target verifier/all-prefix rollback before
  Qwen trained MTP or Gemma assistant/KV sharing/sparse draft vocabulary.
```
Line 1801
```markdown
- [ ] Later explicit codec/distributed/MM/LoRA profiles: do not substitute lossy
  FP8/FP4/KV codecs for original BF16 or assume source/hardware eligibility.
  CUDA-only fusion and CDNA/gfx12 AITER are not unconditional gfx1151 gaps;
  current ROCm Triton speculative GDN needs actual eligibility checks. Generic
  MXFP4 registry falls back for dense Linear; DBO rejects relevant hybrid/MM routes.
```
Line 1893
```markdown
- [ ] Continue Qwen27B/Gemma source/runtime integration independently; merge
  contained completed units promptly. Use pvl-x2 Radeon8060S/gfx1151 ROCm/HIP
  for their GPU qualification/benchmarks; preserve exact HF source identities,
  source-derived complete allocations and full logits/state/cancellation gates.
  Existing remote Ollama GGUF inputs are not approved-HF equivalents. Current
  Vulkan/CUDA parity work is a separate implementation/qualification obligation.
```
Line 1899
```markdown
- [ ] Gemma follow-on: qualify tokenizer/ordinary learned route and broader
  prompt/cached geometry plus learned cancellation/state lifecycle through the
  same engine; selected diagnostic exactness alone grants no public route.
```
Line 1902
```markdown
- [ ] Independent follow-on units continue while short-HF validation runs:
  Qwen authentic H48/128 GDN producer and full64/112-domain schedule, plus Gemma
  family source-bound CPU completion. Preserve actual source geometry and exact
  numerical limits; unavailable learned arithmetic must not use legacy fallback.
```
Line 1906
```markdown
- [ ] Gemma trained Rust execution requires exact learned BF16 arithmetic and
  independent source/state comparison. Payload/tokenizer/original CPU oracle
  now exist; native/serving/performance acceptance remains separate.
```
Line 1917
```markdown
- [ ] Dense27B: bind full trained source/state through bounded row/layer windows;
  amortize immutable reads across compatible prompt/request rows, account
  activation spill and genuine upload readiness. MTP metadata/tensors alone
  do not qualify target or drafter runtime; expert hotsets do not sparsify it.
```
Line 1921
```markdown
- [ ] Gemma4 variants: source-real PLE, normalization/logit caps, SWA/global
  attention, configured K=V/cross-layer sharing, head256/512 and26B-A4B routing.
  Check graph padding cannot route experts or advance roots. Matching trained
  assistants may share target KV/embedding only under actual architecture maps;
  first qualify target execution and complete branch/precision ownership.
```
Line 1926
```markdown
- [ ] Later sparse Qwen: stable finite top-k/tie/block ordering, source-selected
  expert grouping, hyperconnections and deterministic learned PLE lookup lane;
  runtime n-gram proposals are a separate stage. Source-dependent sparse masks
  and reduction/cast profiles cannot be grafted onto ordinary dense attention.
```
Line 1930
```markdown
- [ ] Later DeepSeek: exact CSA/HCA/MLA/indexer/compressor/mHC/YOCO/Engram and
  checkpoint-matched DSpark/Markov/confidence contracts; typed dependency/liveness
  proof may eliminate dead prompt work only after every future state read is
  covered. Truncated bounded replay and perturbed sampling are explicit changed
  profiles, not exact defaults. Existing payload acquisition hold persists.
```
Line 1935
```markdown
- [ ] Later GLM: distinguish KDA from GDN, MLA/DSA index/open-tail state, mHC and
  own trained MTP/taps. CPU/GPU placement, cached-expert group order and FP16
  prefill must have declared arithmetic; geometry or source names do not prove
  interchangeability. Existing payload/device holds persist.
```
Line 1940
```markdown
- [ ] **Independent trained BF16/FLA checkpoint gate:** original
  Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 acquired
  through the existing bounded Rust cache pipeline; independent31-file/
  18-shard full hashes and1199-tensor header/index checks passed.
  Whole-model27B execution remains unqualified; bounded trained operator
  qualifications below do not establish full logits or112 StateRoot domains.
  Genuine original layer0 GDN reference now validates initial chunk64 and true
  cached continuation for teachers11/353,48 value heads and original BF16
  parameters. Plain/observed complete outputs, convolution/recurrent state,
  raw source readsets, full before/after source hashes and original owned
  retirement match. The serializer's V2 stride failure remains preserved;
  V3 raw-bit transport passes12 real PyTorch layouts. This is an independent
  public target. An isolated native composition now passes the authentic H48
  cached slice:804960 input and798720 output words, including the complete
  recurrent state, match independently before/after callers drop. The distinct
  BF16-gamma gated RMS slice also passes61632 intermediate,12288 final and
  24576 retained input words. Source hashes, original ownership, cancellation,
  real pressure and final reservations0 pass; strict/release builds and237
  focused tests pass. These operator changes remain isolated from MAIN;
  initial chunk64, native exp, complete GDN,112-domain state and full inference
  remain unqualified. A separate genuine public reference passes32 pure
  operator cases over16 roles,881856 raw BF16 input/output words, including
  complete248320-row head and17408-column down projection. The isolated
  native wide-role replay now matches all881856 words exactly; real pressure,
  pre-cancel, retained head/source after caller drop and final reservations0
  pass. Strict/release builds and17 source/relocation fixtures pass. External
  probes for other roles do not establish trained producers or full-model
  parity; these changes also remain isolated from MAIN.
  Six actual bounded native-provider startup/lifetime cases pass with the
  provider unloaded. Physical provider allocation/math admission remains open.
  Original
  Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc is now acquired
  by the same bounded Rust pipeline; independent official Git/LFS full12-file
  hashes,632 headers/320 text shapes,596BF16+36F32 tensors pass. Its4.548GB
  shard remains above the default4GiB complete-source guard. Genuine pinned
  official CPU two-profile reference capture now passes archive and owned
  cleanup validation: tokens11/353, four full248320 logits,168 canonical
  domains and60 actual intermediates. Official BF16 loading has617 BF16
  parameters; restoring only36 original F32 tensors gives581 BF16+36 F32.
  The profiles differ in47/49 raw tensors per step despite identical argmax;
  neither establishes Rust2B HF numerical qualification. First capture's
  cleanup-name bug is preserved; the repaired fresh run proves actual nonce
  container absence and process reap. Original Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 pinned
  Transformers5.17/Torch2.13 CPU captures passed archive validation:
  tokens11,353, full248320 logits/all42 domains, actual layer0 stages.
  Keep official473-BF16 loader and source437-BF16+36-F32 profiles distinct;
  first-token argmax321 vs198. Explicit new CPU64 diagnostic vs source-mixed
  reference remains UNQUALIFIED: embeddings/direct layer0 norms and both
  QKV projections exact; layer0 convolution state exact,41/42 domains still
  differ. Full248320 logits differ214245/214285 words, maxabs .22119140625/
  .1875. First token exposes conv/SiLU signedzero; second exposes GDN state.
  Complete pinned convolution, chunk64/cached recurrent, coefficients and
  gated RMS arithmetic, then original GPU/FLA/state/streaming gates before enabling
  trained HF execution or27B serving. User authorizes required runtime/model
  acquisition/testing; dated source-free slice restrictions below are history.
```
Line 1995
```markdown
- [ ] **Next trained reference gate:** qualify exact original HF BF16
  rounding/FLA order and independent source-trained logits/StateRoot;
  then bind the original profile to the existing per-op
  MathematicalBackend/SessionAuthority, with full physical
  device/SSD resource admission. Earlier source-free slices establish no
  full27B logits,112-domain state, native provider admission or GPU support;
  current owner authorization covers the required acquisition and testing.
```
Line 2003
```markdown
- [ ] **Following ME-P0 real trained integration:** fuse the
  accepted analytical original source operators into the ONE
  existing forward_token/MathematicalBackend and
  SessionAuthority execution schedule, qualify original HF BF16
  intermediate casts and FLA GDN accuracy, source-trained exact
  full logits and StateRoot, tokenizer, physical mutable-state
  memory accounting, cancellation and device completion. No
  SSD/physical inference claim follows from the diagnostic bridge.
```
Line 2012
```markdown
- [ ] **ME-P0 next after diagnostics:** wire the analytically verified
  Qwen original operators into the ONE existing forward-plan and
  TaskDriver/SessionAuthority (no second token loop or state issuer),
  with exact source BF16 intermediate cast and original FLA GDN kernels,
  real trusted tokenizer and full 248320 logits/42-or-more StateRoot
  domains against the pinned checkpoint. Only then begin
  SSD-resident streaming and measured Qwen3.8-27B physical throughput.
```
Line 2020
```markdown
- [ ] **ME-P0 next numerical stage:** source-exact original Qwen
  full attention, GDN/MLP, grouped Q/K→V replication, A_log/gate
  transformation and BF16 intermediate numerical schedule using the
  shared original TaskDriver/StateRoot. Qualify tiny independent
  analytic operator/state gates before real approved trained Qwen3.8
  27B original full-vocabulary reference. Measured original Qwen3.5
  2B CPU/GPU end-to-end performance also remains open.
```
Line 2028
```markdown
- [ ] **ME-P0 next:** bind source-approved original Qwen3.8 27B
  tensor/index/config and tokenizer to the existing mathematical engine
  with authentic head/axis geometry, strict trained CPU full logits/
  StateRoot, then source-verifiable immutable SSD extents with stable
  leased memory and measured decode/prefill. First finish measured
  Qwen3.5 2B CPU/approved GPU end-to-end performance and
  cancellation/physical readiness. Preserve no model/SDK downloads
  and held device launch policies without explicit authorization.
```
Line 2037
```markdown
- [ ] **ACTIVE NEXT: ME-P0 Qwen3.5 2B then Qwen3.8 27B.**
  Begin with original qualified Qwen3.5 .8B/2B CPU and resident GPU
  source/state oracles, inspect release source ownership and exact
  model-2B profiling on the permitted CPU/GPU devices. Keep tests
  bounded to existing 8K context now; 16K/32K extensions remain
  separate numerical gates. Qualify a stable single-model fast path,
  original tokenizer/math/KV/recurrent/StateRoot and actual device
  completion first. Then implement checked immutable source shard leases
  above the present 4GiB executable-source gate and Qwen3.8 27B
  complete trained CPU logits, including SSD streaming and quant-aware
  physical placement. Do not fetch weights or launch held Renoir/gfx90c
  hardware without the corresponding permission and source integrity.
```
Line 2049
```markdown
- [ ] **NEXT after Qwen: ME-P1 Gemma4 E2B→26B-A4B→31B**, independently
  source-bind tensors/reference semantics, PLE/MoE/dense quantization
  and trained CPU→GPU correctness before measured throughput
  optimization. **ME-P2 Qwen3.8 Flash-Next** follows with separately
  verified learned n-gram embedding/4B MTP heads, QSA/GDN/MoE and
  explicit Q2/~3.5bpw/Q4 source quant choices (NOT guessed files),
  speculative n-gram as a distinct runtime optimization. Other OSS,
  ASR/TTS/image/video/decision execution and multi-model router remain
  on their own deferred source-real gates.
```
Line 2058
```markdown
- [ ] Preserve direct one-model-per-process execution and one
  shared-instance-many-pipelines as **one Rust fabric**; the accepted
  YAML DAG/compiler and extension schemas add no inference backend.
  Latest21Oct owner request authorizes parallel recursive pipeline/profile
  design after independent engine research. It must not delay ME-P0/P1 or
  imply new trained context/media/router execution.
```
Line 2065
```markdown
- [ ] Enforce new owner priority: Qwen3.5 .8B regression, Qwen3.5
  2B highest-perf trained CPU/GPU, Qwen3.8 27B with SSD
  streaming/owned shard tensors, Gemma4 E2B, 26B-A4B, dense 31B,
  then Qwen3.8 Flash-Next QSA/GDN/MoE/gated residual/MTP
  and 51B learned n-gram embeddings. Every additional DeepSeek,
  GLM/Muse/Mistral/Llama family has a typed NOT IMPLEMENTED
  source contract until distinct trained CPU and GPU gates pass.
  No subfamily is generalized from metadata-only source support.
```
Line 2073
```markdown
- [ ] Treat single-model local GGUF execution and multi-model
  pipeline-qualified execution as two frontends of ONE TaskDriver/
  SourceIdentity/StateRoot fabric. A reusable model instance
  serves multiple routes without another model process or implicit
  source promotion; named replicas/adapters require separate
  physical memory admission.
```
Line 2080
```markdown
- [ ] After the accepted source-acquisition v1 cutover, use the existing
  pinned HF index-first path to inspect explicit original Qwen3.8-27B and
  Gemma4 26B-A4B index/config/tokenizer/chat/processor identities
  (see [acquisition v1 handoff](../model-acquisition/README.md)).
  Select an authorized exact revision and admitted local host. Do not treat
  synthetic >51GB transfer-plan tests, public model pages or cached bytes
  as authorization, execution-ready source, or trained CPU parity.
  2026-10-18 tokenless live metadata-only HF source observation resolved
  Qwen3.8-27B to `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
  (18 shards, 55,586,113,293 selected bytes) and Gemma4-26B-A4B-it
  to `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
  (2 shards, 51,644,338,194 selected bytes); Gemma4 E2B-it commit
  `3e22461f65e89153144f8adb70e3b8c2cc9845a7`
  (1 unsharded safetensors, 10,278,848,001 selected bytes).
  No trained weights downloaded, locally owned, header-audited or
  model-execution-qualified yet.
```
Line 2097
```markdown
- [ ] Acquire/bind authorized original config/index/tokenizer/checkpoint identities and choose a capable admitted host. Large BF16 sources exceed current local RAM; current executable source limit stays 4 GiB.
```
Line 2098
```markdown
- [ ] Qualify real large (>4GiB) original trained shard payload on an
  authorized capable host using the already verified owned-shard
  implementation from 93a5622; independently measure resident
  allocation/physical RAM pressure and immutable lease lifetime. Next,
  develop the separately admitted SSD streaming extent architecture.
  The bounded source-only synthetic tests do not establish real large
  learned weight loading.
```
Line 2105
```markdown
- [ ] Qwen3.8 27B: original HF grouped-head ordering and Q/K replication 16→48, explicit converted-profile permutations, untied head and source-derived norm/RoPE geometry.
```
Line 2106
```markdown
- [ ] Gemma E2B/26B: shared GELU/multiply/scale/soft-cap, proportional RoPE, value norm/sliding/shared KV, E2B PLE/doubled FFN and 26B K=V/MoE branches; choose and qualify the exact reference-framework numerical schedule.
```
Line 2107
```markdown
- [ ] Qualify actual trained CPU operators/full vocabulary/state/nonzero replay, official tokenization/templates/reasoning/stop behavior, sessions, rollback/checkpoints and resource refusal.
```
Line 2108
```markdown
- [ ] Add the same source-bound forward plans and full physical GPU qualification per eligible device, preserving all state/actual-completion/cancellation guarantees.
```
Line 2109
```markdown
- [ ] Keep distinct future heavy/hybrid recipes (Qwen Flash-Next, GLM, MiMo and source-defined QSA/MLA/KDA/indexers/hyperconnections), and broaden dense/encoder/pooling/reranking/LoRA support only through independent model/codec/backend gates.
```
Line 2110
```markdown
- [ ] Preserve CPU-first family priorities; already-authorized parallel basics do not authorize model/SDK downloads or unsupported whole-model claims.
```
Line 2112
```markdown
- [ ] Bind explicit original HF versus converted Qwen source profiles. Conversion permutes grouped/tiled V projections/constants/convolution/output, uses -exp(A_log) and adds1 to non-GDN norms; GDN swish is SiLU while full-attention gating remains sigmoid.
```
Line 2113
```markdown
- [ ] Choose and independently qualify Gemma26B reference-framework routing/top-k/reduction/scale placement before production execution. Five analytic test-local routing cases are not trained source parity.
```
Line 3684
```markdown
- [ ] Qualify independently selected NanoJev-like calibrated decision
  model sources under the same model/source/cache/residency authority.
  Register finite choice/boolean/score or include/omit heads without
  assuming a specific research checkpoint. Validate calibrated
  probabilities and per-question source-bound state, batching, thresholds,
  accepted/rejected context records and decision-fallback semantics
  before enabling generic context-filter execution; pipeline check alone
  provides only typed static intent.
```
Line 3697
```markdown
- [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
```
Line 3698
```markdown
- [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
```
Line 3714
```markdown
- [ ] These are fit/admission results only. Physical correctness, continuation,
  replay, faults and state-history qualification remain required for each cell
  before production use; .8B real-model qualification is blocked on a qualified
  native/reference bundle, not on model-source visibility.
```
Line 3733
```markdown
- [ ] Real physical after-launch cancellation/fault and real-model shutdown
  remain required with the approved .8B source; source-free ownership success
  does not substitute for those device tests.
```
Line 3749
```markdown
- [ ] This provides the committed-root comparison surface for the real .8B
  47→50 parity harness; it does not substitute for the blocked physical run.
```
Line 3772
```markdown
- [ ] Execute both phases serially as soon as the approved .8B safetensor shard
  becomes visible to the connector. Do not download or substitute source.
```
Line 3801
```markdown
- [ ] Physical execution is currently blocked by provider identity, not code:
  the verifier is pinned to libcublas.so.12 bytes=105,140,976 SHA256
  d63456d94f1b8e2408a8a9538c8740eb474c9eba48a84f420b15e2e10fbcd048
  and libcublasLt.so.12 bytes=749,205,904 SHA256
  96ddf4891ca4f4ed1475966783a9185df2abd64a81c3cc713b96d036696fc541.
  Historical validated runs used
  /usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/, but those held
  DSOs are not visible through the current connector. The available Nix CUDA
  12.9.2.10 DSOs have different sizes/hashes. Do not repin or substitute them
  without an explicit source/provider qualification decision.
```
Line 3928
```markdown
- [ ] When the approved source tree, pinned native bundle payloads and pinned
  provider DSOs reappear, use this wrapper with a fresh evidence path; no manual
  phase ordering is required.
```
Line 4903
```markdown
- [ ] X2 remains physically dirty and the blocker is now the host KFD/process-
  lifetime cleanup boundary represented by owner `2406838`, not source opening,
  HTTP, or generic dotlink execution. Do not launch another27B **or ROCm2B** while
  that owner/VRAM remains. Do not implicitly reset the GPU, restart dotlink, kill
  an unseen host process, or force KFD reclamation. Running kernel is7.3.1 while
  the current-system kernel path points at7.3.3; that is an observation only, not
  evidence that a reboot/update fixes this incident. Any operator-level recovery
  should be explicit before model work resumes. Accepted66-call and populated1K/2K
  references remain absent; never fabricate/repin them.
```

#### [.agents/plans/multimodal/TODO.md](../../../plans/multimodal/TODO.md)

Line 12
```markdown
- [ ] Opt-in, source-granted context-filter outputs as bounded,
  immutable, typed hints to ASR, acoustic-first diarization,
  transcript-text and separately source-qualified speaker-preserving
  translation stages. Default only prior committed session user/assistant
  records; opt-in tool call/result, app system/developer prompts and
  explicitly authorized shared data permitted. Generic include/exclude
  and typed decision-model choices operate after source ownership checks.
  Unsupported original ASR prompt dialect refuses or uses a separately
  verified correction stage. Actual audio A/B WER/CER/DER/translation
  adequacy, timestamp/partial-output correctness, consent/authorization
  and canceled-turn isolation are required before any runtime claim.
```
Line 24
```markdown
- [ ] Model each ASR (Qwen ASR/Whisper/Canary/Parakeet),
  diarization (separately sourced speaker recognition), LM, Qwen TTS,
  Qwen Image2.1 and future video as registered typed components,
  not separate per-node subprocesses. The ASR→speaker-tagged
  transcript→LLM→TTS single coherent pipeline must include rational
  clocks, codec validity, VAD, per-turn epochs, barge-in,
  bounded fanout/backpressure and correct playback ACK frontiers.
  Current TOML/audio/image graph skeleton has NO real media runtime.
```
Line 32
```markdown
- [ ] Enable native progressive image output only at complete
  source-valid VAE/tile/frame boundaries; partial latents or
  unverified solver steps are never playable. Actual media clocks,
  atomic commit barriers, ROS/transport and tested streaming
  quality/latency require source-real gates.
```
Line 38
```markdown
- [ ] Add typed sample/frame/codebook/latent/decision values, rational clocks, checked conversions and complete source-bound component/codec/processor assemblies.
```
Line 39
```markdown
- [ ] Prove a small real non-token encoder/decision task and bounded iterative task through the existing engine before broad media claims.
```
Line 40
```markdown
- [ ] Qualify CPU-first original ASR and non-AR TTS (Whisper/Parakeet and Kokoro candidates); then actual backend execution and measured streaming/audio quality.
```
Line 41
```markdown
- [ ] Add depth-AR/RVQ speech, dual-AR codebook TTS and genuine codec-based duplex neural audio (including Qwen-Omni) where source/license/resources permit; mock codecs or text cascades do not establish native support.
```
Line 42
```markdown
- [ ] Qualify seeded source-exact image flow/editing conditioner+VAE pipelines, then video temporal/3D-VAE/expert switching and synchronized AV commit groups; candidate families remain separately gated.
```
Line 43
```markdown
- [ ] Keep ternary PTQ/Hadamard codecs, schema/calibration decision heads and specialist encoders as independent codec/model/task gates, not aliases of Qwen.
```
Line 44
```markdown
- [ ] Implement RealtimeSession lanes/epochs, bounded media buffers, VAD/barge-in, presentation/ack/playback frontiers and transactional rollback without speculative/partial media leakage.
```
Line 45
```markdown
- [ ] Add per-model transport capabilities and authorized hosted TaskService adapters with privacy/cost/idempotency/Unknown reconciliation; no duplicate local runtime or guessed realtime guarantees.
```
Line 46
```markdown
- [ ] Complete MM-01..24 plus model-specific ASR/TTS/image/video/decision quality/clock/resource suites; no real media-model support follows from source-free mocks.
```
Line 59
```markdown
- [ ] MM-D1/MM-01/MM-15: checked rational sample/frame/codec clocks, 44.1/48 kHz to 16/24 kHz and 24000/1001 or 30000/1001 FPS, long-duration remainder, discontinuity, overflow and bounded parser/buffer refusal.
```
Line 60
```markdown
- [ ] MM-D2/MM-02: complete source/processor/codec/license assemblies; wrong conditioner/shape/mask, missing source transform and cross-session mutable leakage refuse before use.
```
Line 61
```markdown
- [ ] MM-D3/MM-03..09: seeded solver/RNG and direct finite decision state, CTC/RNNT/TDT distinction, complete RVQ depth and joint AV commit; interrupted/stale device work never publishes or exposes media.
```
Line 62
```markdown
- [ ] MM-ASR-01..12: actual frontend/window/blank/predictor/duration/language/timestamp/diarization source fixtures; offline-only checkpoint refuses streaming, malicious audio bounded before allocation, sessions isolated.
```
Line 63
```markdown
- [ ] MM-TTS-01..12: non-AR phoneme/duration/vocoder and exact PCM count; incomplete 9/10 RVQ frame unplayable, codec-rate swap refused, overlap/voice generation and duplex/barge-in/state/lease boundaries correct.
```
Line 64
```markdown
- [ ] MM-IMG-01..12: source conditioner/solver/CFG/seed/mask/VAE/color and generation-entrypoint traces; invalid source stage/crop/processor fails, cancel retains old root and unknown physical handles, source/license/hosted status truthful.
```
Line 65
```markdown
- [ ] MM-VID-01..15: temporal VAE/latent crop/frame count, Wan timestep experts, source tile masks/rectangular attention, AV cross-attention/joint clocks, invalid GOP/backpressure, hot reload, cancellation and whole-assembly admission.
```
Line 66
```markdown
- [ ] MM-DEC-01..06: finite and joint schema head options/order/null/refusal/calibration against original source; generated text is not source-equivalent, external egress refused without authorization.
```
Line 67
```markdown
- [ ] MM-BON-01..08: PTQ1_0/PQ2_0 packed source scales/signs/padding plus mandatory 1024 Hadamard activation transform; wrong codec or plain-Q2 path refused, original scalar/CPU/device source parity separately qualified.
```
Line 68
```markdown
- [ ] MM-13..17/MM-19: real per-session/turn/transport epochs; stale ACK ignored, duplicate reconnect cursor idempotent/authenticated/bounded, playback progress remains uncertain when missing, slow clients do not release device leases or grow queues indefinitely.
```
Line 69
```markdown
- [ ] MM-18/MM-22/MM-23: ten speech/five video mixed jobs, fair shared physical admission and legal solver/frame yield; no per-packet catalog/router/global snapshot or silent precision/step downgrade, coupled output stays unplayable until both tracks valid.
```
Line 70
```markdown
- [ ] MM-SRV-01..12/MM-20/21/24: exact versioned SDK/protocol/field/task conformance, hosted accepted-timeout Unknown/idempotent reconciliation, callback/signature/TTL/MIME bounds, malformed media/unauthorized egress/cross-tenant replay refused before side effects.
```
Line 71
```markdown
- [ ] MM-I0 change-radius drill: small encoder/finite task and iterative mock use existing source/state/resource owners; no central router/worker rewrite or duplicate runtime; original Qwen gates stay unchanged.
```
Line 72
```markdown
- [ ] Eligible source-real CPU→physical full-model→playable-stream→soft-QoS gates: exact licensed checkpoints/processors/codecs and original quality/state oracles, real negative cancellation/admission/replay tests and measured cold/warm tails/memory. Mock/reference/region/hosted results never promote another tier.
```
Line 73
```markdown
- [ ] Resolve realtime section18 policy choices explicitly (media numeric policy, first sources, SLO/clock uncertainty, mid-turn changes, persistence, biometric/asset consent, hosted cost/egress, transport packaging and safe physical recovery). User examples do not establish released model IDs or grant execution/provider/download authority.
```

#### [.agents/plans/numerics-and-context/TODO.md](../../../plans/numerics-and-context/TODO.md)

Line 534
```markdown
- [ ] Implement genuine source-profile multi-row math and call-free lowering.
  Current GDN phases are `InitialOne`/`CachedOne`; attention/source records cap64.
  Pinned original multi-row GDN uses `torch.linalg.solve_triangular` on padded64
  systems, not the initial-one simplification. Preserve exact contracts and
  separate CPU-source BF16 residual/eager-attention semantics from CUDA math.
  Keep all prior accepted arithmetic/lifetime evidence; production stays disabled.
```
Line 543
```markdown
- [ ] Owner30Oct expands completion to `pvl-l5` CUDA `.8B`/`2B` and `pvl-x2`
  ROCm `.8B`/`2B`/`27B`, genuine active contexts through supported fit, then
  C1/C4/C8/C16/C32/C64 serving correctness and matched vLLM optimization.
  Use x2 resources as needed; no routine permission prompts. The current27B
  finite unit is a prerequisite, not completion of ordinary/context/concurrency
  routes. Performance follows qualified cells; record every loss/unrun scope.
```
Line 553
```markdown
- [ ] Recover the exact additional2B reference `TextCutlassBf16Sm80` image
  (3,965,472 bytes; identity in `cuda/native/cubin_manifests.rs`). Approved2B
  model bytes are already in the canonical cache and load successfully. No match
  among1,252 SM80 images extracted from retained cuBLAS/cuBLASLt/Torch/VLLM
  libraries, nor their accessible embedded ELF inventory. The remote project
  cache also has no matching-size candidate. No substitution/repin.
```
Line 559
```markdown
- [ ] Obtain independently trusted active-context comparison inputs. The retained
  Rust reference is finite cached47→50 at512 capacity; the Python reference
  protocol is also finite, and requires retained original/capture-source,
  observer/collector and owner inputs not found in the current qualification
  root. Capacity-only48-token runs and analytic32K attention do not close this.
  Do not restore deleted runs or weaken the reference to manufacture acceptance.
```
Line 565
```markdown
- [ ] Finish ROCm on `pvl-x2`, explicitly authorized30Oct without waiting for
  missing CUDA references. Reuse cached approved sources; owner permits needed
  2B/9B/27B downloads through canonical XDG cache. No SDK/device-privilege changes.
  Preserve completed CUDA lifecycle/source gates and separate wider numerical scopes.
```
Line 591
```markdown
- [ ] Broader CUDA active-context/2B numerical coverage remains open; the CUDA
  checkpoint's final gate passed. ROCm continuation is active as directed above.
```
Line 608
```markdown
- [ ] Resolve ordinary cuBLAS ownership before model math. Fresh phase 2 fails
  `cublasCreate_v2` status 1 with one denied `cuGetExportTable` call, UUID
  `6bd5fb6c5bf4e74a8987d93912fd9df9`; allocation attempts/charges are zero and
  observation buffers do not overflow. A legacy `cuGraphInstantiate` lookup
  also refuses. The existing model-free dynamic-row identity test reproduces
  the same startup failure, before any GEMM. No opaque table passthrough or
  preloading around admission.
```
Line 615
```markdown
- [ ] Resume fresh ordinary comparison using the independently retained digest;
  then physical lifecycle/shutdown and admitted contexts. Production routing
  stays disabled. CUDA correctness precedes ROCm on `pvl-x2`; no subagents or
  benchmark campaign during this continuation.
```
Line 652
```markdown
- [ ] Requalify cached47→48→49→50, affected faults/cancellation/retirement and
  real-model shutdown on the assembled source; then `.8B` 512/1K/2K/4K/8K and
  16K/32K. Admit `2B` contexts only where the exact two-root resource plan fits.
```
Line 655
```markdown
- [ ] Run the final isolated `scripts/check.sh`, then the single serial matched
  campaign in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. No 27 Oct
  performance cell has run.
```
Line 669
```markdown
- [ ] Remove remaining shared rotary fault assertions/fixed-prompt qualifier
  dependency and case-driven model/GDN/native dispatch. Implement genuine
  parameterized kernels and explicit numerical configurations; do not move or
  rename test whitelists into runtime descriptors. Original CUDA scalar/source
  facts stay Rust fixtures. Parametric source proof/design is available only.
```
Line 677
```markdown
- [~] Sequential continuation after serving shutdown: fresh .8B prompt47/48/49/50
  originals, matching native profiles, real-model shutdown/faults, genuine long
  contexts/backend routes, then optimized matched C16 and27B. All23 approved
  model members freshly SHA-verified. New parameterized reference collector
  preserves original math/state/fullV/source validators and exact owner; source
  controls pass. Fresh47/48/49/50 original pairs now pass all24/all42, fullV,
  consumed priors and natural feedback;47 uses explicit separate postvalidation
  after its original controller report-size failure. Fresh complete packed
  v3 captures47–50 now pass; native comparisons remain pending. Native fresh48–50 remains
  unsupported until actual source/ABI/physical qualification.
```
Line 692
```markdown
- [~] Apply [all-model correctness policy](CORRECTNESS_POLICY.md), based on
  pinned vLLM/llama.cpp. Sol6.1 xhigh owns every lane; this supersedes older
  Pi/Astra assignments and performance-first continuations below.
```
Line 695
```markdown
- [ ] .8B initial47/48/49/50 and cached47→50: actual independent original and
  native outputs/state/physical closure. Original case5 strict FAIL101 remains;
  original N1/B4 QKVZ itself differs by six BF16 words at identical frontier47
  operands. The historical fifteen-transition archive lacks paired N1 frontier50;
  fresh47–50 original trajectories are now independently available. This explains
  the diagnostic, not native model acceptance.
```
Line 701
```markdown
- [ ] Genuine .8B512/1024/2048/4096/8192, then16K/32K context/state/feedback;
  corresponding original BF16 CPU/ROCm/Vulkan full-model routes are missing.
  GGUF, synthetic operators and finite other-model proofs stay separate. Local
  Renoir/gfx90c launch/recovery hold remains. Performance and27B follow this
  correctness sequence; earlier finite timing facts remain historical.
```
Line 707
```markdown
- [ ] **Next one short-HF unit, then matched benchmarks:** both approved .8B/2B
  sources, canonical/ragged47/57/62/67/72 plus genuine cached feedback, original
  active8/caps and existing worker. Stage generic bounded storage/liveness,
  checked runtime logical views/epochs, complete lowerer access/tap ownership and
  pooled primitive scratch; current metadata planner alone grants no alias/fit.
  Preserve old source/precision/native gates. Benchmark the whole qualified short
  matrix together, then extend long contexts; unrelated27B/Gemma continue.
```
Line 715
```markdown
- [ ] Actualcanonical47projectiondiscovery1 completed original PLAIN+OBSERVED/source/ownedcleanup, but exactcommon state.recurrent.after call0 differs. NewOBS cumsum/KKT/H/output selections differacceptedreference1; selectionvariance is verified, specificcause unproved. Independent actual metadata identity/layout gate now passes separately; no fullmodel/packedargs/native/perf acceptance.
```
Line 716
```markdown
- [ ] Qualify actual canonical short47input/max8output/EOS248046 and ragged57/62/67/72 prompts; exact source/profile/numerical schedule and original all24/all42/fullV/actual sampler. Extend genuine rotary/ABI/control coverage as required, then original worker/HTTP and C1/2/4/8. Old GGUF diagnostic shapes do not grant HF parity.
```
Line 717
```markdown
- [ ] Distinct native2B source opening/2048wide ordinary+dualRMS/projection+6144MLP/head/970window tied table+4096B source-row actor. Actual2B prefill PTX differs in cumsum, scaled-dot KKT, recompute W/U and chunk output; matching GDN geometry and different cache keys are not an execution permit. Preserve actual reference3/source/relative5GiB boundary; derive physical fit, then same fullmodel/natural/fault/serving closure. Matched short benchmarks, long contexts and dense27B follow actual parity. End-to-end benchmarks remain unexecuted.
```
Line 718
```markdown
- [ ] Investigate actual2B discovery2 PLAIN outlier: both lanes finish/source/ownedcleanup pass, OBSERVED matches acceptedreference3, but PLAIN first differs at call2/layer8 recurrent state and branch/residual, then consumed downstream/fullV. Conv.after is only its last3 cache rows; no proof all upstream conv outputs match. Ordinary layer0 RMS10boundaries/565248B match independently. Fullmodel discovery remains unaccepted; source audit confirms timing-based autotuning but no specific cause; unchanged PLAINrepeat1 completed with exact reproduction. Independent RMS leaf reference accepted after complete source/IR/byte gates (565248B boundaries/sourceembedding,4096B gamma); native2048 component physical comparisons/faults/fullgate20 now pass separately, explicit parent-failure boundary retained. Unchanged PLAINrepeat1 reproduces discovery2PLAIN exactly across113713152all42+11168652common+6117576final+565248RMS B, still548/21/3different records versusOBSERVED/reference3. Python-only actual selection2 diagnostic now completes18records/lane and strict source/common/final/prior/all42/RMS gates PASS despite four differing selected stageconfigs. Different configuration alone is insufficient; the earlier reproducible outlier remains unresolved.
```
Line 721
```markdown
- [ ] Native continuation: genuine47 current-root/position/provider/cache coverage, cached2B histories and whole-model admission remain open. Isolated2B QKVZ/BA phase51 and actual six-node source prefix/GDN phase52 are accepted below; initial1/64 stops before GdnOut. Original full24 permit stays guarded.
```
Line 722
```markdown
- [ ] Current original2B KKT causal leaf1:29frozenchildren/23pure guards, actual original source/ownedcleanup and ordinaryRMS565248B pass. Four KKT configs/two repeats produce bit-identical A/F32+Ai/BF16 (all72comparisons0), but every solve uses the SAME2warps/4stages selected kernel: this does not compare solve variants. Strict original model reference still FAILS; current run reproduces prior PLAIN outlier byte-for-byte131564628B/27files. No tuner override or failure waiver; KKT config alone does not explain this case. Physical allocator peak remains unknown.
```
Line 723
```markdown
- [ ] Canonical47 failure narrowed in parallel: three separate PLAIN runs share the same all42 record differences; their OBSERVED lanes match acceptedreference1. Original late-H pair1 now reproduces oldbad PLAIN/good OBSERVED actual state bytes under healthy source/owned cleanup; original raw comparison remains FAIL. Inputs to H already differ: W59BF16words, U9BF16words (token34/head4); K/G/H0/history exact, Vnew=U, finalHT1002F32words differ. Later failed-pair solve-counterfactual1 directly captures equal operands/F32A and first solve.Ai differences, below. This earlier late-H capture alone did not localize the cause.
```
Line 724
```markdown
- [ ] Post-recompute47 investigation: attempt1 observer refused copied callable-grid assumption; original caller uses literal(1,16), failed attempt/cleanup retained. Narrowv2/28guards/peer review +48files/33parents/21runtime/3historypins PASS; actual attempt2 source/owned cleanup and original pair/common/fullV/all42 gates PASS. Seven actual K/V/beta/G/Ai/W/U records872320B/lane all equal good35; neither lane reproduces badW/U, so no historical cause/fix. Same-input original solve/recompute counterfactual proposed to test the actual observed warp2/warp4 solve selections without production tuner mutation.
```
Line 725
```markdown
- [ ] Repair47 exact arithmetic binding at existing provider/preparation seam; authenticate declared candidate and actual original code/ABI/launch histories, qualify finite owned solve variants, then connected full47+cached histories. Broad geometry/source equality cannot establish byte equivalence across two proven unequal solve implementations. No tuner forcing, expected-word selection, tolerance relaxation or failed-parent waiver; all18 GDN layer/eight-call identity coverage and fullmodel gates remain open.
```
Line 727
```markdown
- [ ] Retired2B postAttention1 parent gate remains CLOSED: bothlanes healthy/newlayer0pairedboundaries/source/native14op PASS. Fresh L8 pair3 source/lifetimes/full37paired archives verified after22observer+5host-schema guards: dual/RMS/QKVZ/BA/fullConv/preparedQKV/coefficients/cumulativeG/KKT A exact; FIRST solveAi14BF16differences, W96/U17/H2048. Actualsolve configs2warps/3stages versus4/4 and fullPTX differ; currentHT hashes reproduce prior same-lane split. Its original fullV/all42 failures remain fatal, RMSPASS. Separate new original MLP/ACT reference success and fixedOBS-only component successor do not accept this failedparent. Retired same-input originalsolve/cross-recompute leaf3 PASS: same actual794640B inputs; solve2warps/3stages reproducesPLAIN and4/4 reproducesOBS, Ai14/W96/U17 word split exact under BOTH recompute8/3 and8/4, twice; all12 returned completePTX/cachehashes equal actualoriginal variants. This isolates that split to solve configuration; it does not repair the original parent or prove earlier uncaptured inputs. Previous72 comparisons did not vary solve configuration.
```
Line 728
```markdown
- [ ] Next: all24/all42/fullV/feedback/cached47 histories and workerHTTP parity. New original2B MLP+activationcapture1 passes strict original common/fullV/prior/all42/RMS/postAttention/MLP reference gates and captures two6144activation packets; ROOTpostvalidation/native2B path/fullmodel remainpending. Earlier failed postAttention parents remainfailed; predeclared fixedOBSpost1 successor target unchanged. MatchedC1/2/4/8 benchmarks follow parity, then longcontexts and27B.
```
Line 729
```markdown
- [ ] Post-parity overhead follow-up: consider immutable GdnArithmetic same-object pointer shortcut before structural fallback; source-valid review only, no measured speedup or code change.
```
Line 885
```markdown
- [ ] Qualify original-row Q4_0_8x8 QKV/Z using existing source projection math
  against native fields6/38 before changing any equation. Native operands are
  CPU_REPACK Q4_0, distinct from Q8_0/Zen BLAS; actual inner Q4 dispatch is
  source-derived, not freshly instrumented. QKV M6144 needs separate closed
  geometry; do not raise tinyBLAS limits. Then compose existing convolution,
  SiLU and grouped Q/K normalization with retained raw6144×3 history.
```
Line 891
```markdown
- [ ] Nonzero cached-prior, live producer, full temporal/default-bulk route/
  profile/state binding and default8K qualification. Retained native bulk64
  versus AR1 upstream inputs match2097152 words plus1572864 four-tap operand
  words; that comparison is not a Rust producer proof. Current
  Q/K/V/prior/Z remain explicit observations; gain lacks separate capture.
  Sliced CPU proofs confer no complete-model/vLLM or whole-host RAM qualification.
```
Line 897
```markdown
- [ ] MAIN full formatting still flags only the preserved SiLU draft
  `resident_program/silu.rs:91`; bytes match its pre-existing checkpoint.
  Do not alter another owner's draft.
```
Line 903
```markdown
- [ ] **vLLM parity remains open:** implement and physically qualify its own
  CUDA arithmetic/cast/layout profile; complete initial/continued prefill and
  cached-decode GDN under that profile; close full .8B/2B/27B logits/state and
  long-context gates, then matched default/warm/concurrent serving performance.
  Current GGUF CPU operator proofs and historical cold-eager TTFT observations
  establish no completion percentage, cross-engine equivalence or new speedup.
```
Line 910
```markdown
- [ ] **Required three-model correctness gate (owner,20 Oct):** resolve
  independent original-source CPU8K GDN divergence for BOTH original
  Qwen3.5 models without loosening tolerances or changing declared source
  arithmetic. This is required alongside original Qwen3.8-27B correctness,
  matched serving/model benchmarks and shared-engine performance work.
  Short-context CPU/B1/native exactness and closed original-HF operator
  proofs do not close this independent GGUF long-context issue. Recover
  exact raw teacher prefixes and pinned native arithmetic/chunk settings,
  locate the first state/stage discrepancy, then rerun independent long
  context and the accepted short corpus after any implementation fix.
```
Line 920
```markdown
- [ ] Extend genuine resident GPU context/corpus qualification beyond the currently accepted 512 consumed tokens, including capacity/window/padding/replay boundaries.
```
Line 921
```markdown
- [ ] Run genuine whole-model 16K/32K CPU/GPU gates only after prerequisites; functional 8K success is not independent long-context numerical closure.
```
Line 922
```markdown
- [ ] Keep internal full-logit/all-state/trace bit parity distinct from independent native-source stage/top20 comparisons, including the known 2B 56 signed-zero distinctions.
```
Line 923
```markdown
- [ ] Broaden prompts/tokenizers/precision profiles and sampling quality only with independent oracles, exact history and explicit qualified ranges.
```
Line 925
```markdown
- [ ] Diagnose identical teacher-forced prefixes512/1024/2048/4096/8192 against pinned llama.cpp0.6.0/build11429 `d812350`, CPU/F32 KV and Flash Attention off. Fix the physical microbatch/chunk/arithmetic schedule and compare per-head GDN state, gain/beta, quantization and AR-versus-bulk recurrence; distinguish replay correctness from arithmetic.
```
Line 926
```markdown
- [ ] Compare native ubatch1/64/256/512 only within bounded feasible runs; the historical full ubatch1 capture did not finish. Use raw token IDs to avoid incomplete UTF-8 HTTP rows. Recheck short corpus, layers, state and actual8K after any fix; retain original functional0.45 shared-top20-logprob/0.05 top-token-probability limits and strict source-bit operator gates.
```
Line 1286
```markdown
- [ ] Naturalfeedback/current-root publication and serving integration through originalSession/ResidentProgram. Forced353 diagnostics remainfrontier0/unpublished; candidate IDs[198,599,8,72,18] were not fed back. Separate source-staged per-call binding/publication unit in progress. No serving/performance/fullmodel-default-route acceptance; newimplementation remainsISOonly.
```
Line 1288
```markdown
- [ ] Native2B original-source all-state/natural-feedback qualification and serving integration. Reference success does not establish Zerogravity inference, a driver hard cap or unknown transient highwater; actual baseline is separate from requested relative memory. Benchmarks/longcontexts/27B runtime remain OPEN.
```
Line 1303
```markdown
- [ ] Real current-source qualification remains mandatory before production routing: .8B natural/current-root parity including cached 47→50, physical fault/cancellation/retirement and real-model shutdown, then .8B 512/1K/2K/4K/8K and 16K/32K. Admit 2B contexts only where the exact two-root plan fits.
```
Line 1304
```markdown
- [ ] Current physical blocker: the approved .8B source is now visible at `/home/pvl/.cache/abird/zerogravity/external-baselines/models/Qwen--Qwen3.5-0.8B/2fc06364715b967f1860aea9cf38778875588b17`; its 1,746,942,600-byte safetensor SHA256 is exactly `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The transient `.agents/runs` native bundle was intentionally purged and no `cuda-kernels.json`/legacy `short-hf-native.json` bundle remains under the repo or user cache. Reacquire/regenerate the qualified native/reference bundle through the maintained capture path; do not restore deleted run directories or substitute another model source.
```
Line 1319
```markdown
- [ ] These are fit/admission results only. Physical correctness, continuation,
  replay, faults and state-history qualification remain required for each cell
  before production use; .8B real-model qualification is blocked on a qualified
  native/reference bundle, not on model-source visibility.
```
Line 1338
```markdown
- [ ] Real physical after-launch cancellation/fault and real-model shutdown
  remain required with the approved .8B source; source-free ownership success
  does not substitute for those device tests.
```
Line 1354
```markdown
- [ ] This provides the committed-root comparison surface for the real .8B
  47→50 parity harness; it does not substitute for the blocked physical run.
```
Line 1377
```markdown
- [ ] Execute both phases serially as soon as the approved .8B safetensor shard
  becomes visible to the connector. Do not download or substitute source.
```
Line 1404
```markdown
- [ ] Physical execution is currently blocked by provider identity, not code:
  the verifier is pinned to libcublas.so.12 bytes=105,140,976 SHA256
  d63456d94f1b8e2408a8a9538c8740eb474c9eba48a84f420b15e2e10fbcd048
  and libcublasLt.so.12 bytes=749,205,904 SHA256
  96ddf4891ca4f4ed1475966783a9185df2abd64a81c3cc713b96d036696fc541.
  Historical validated runs used
  /usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/, but those held
  DSOs are not visible through the current connector. The available Nix CUDA
  12.9.2.10 DSOs have different sizes/hashes. Do not repin or substitute them
  without an explicit source/provider qualification decision.
```
Line 1531
```markdown
- [ ] When the approved source tree, pinned native bundle payloads and pinned
  provider DSOs reappear, use this wrapper with a fresh evidence path; no manual
  phase ordering is required.
```

#### [.agents/plans/pipeline-composition/FORMATS.md](../../../plans/pipeline-composition/FORMATS.md)

Line 67
```markdown
- [ ] Pin the exact released variant: original container metadata, byte order,
  block sizes, codes, scales/offsets, exceptional values and source hashes.
  Add recognition only with independently checked codec fixtures and bounded
  malformed/truncated/overflow refusals. Unknown variants remain Unsupported.
```
Line 71
```markdown
- [ ] Declare each operator's weight/input/output layout, activation coding,
  accumulation/reduction, rounding/cast and geometry contract before measuring.
  Preserve exact existing source-bit limits; a different contract is separately
  qualified rather than silently substituting dequantized F32 or BF16.
```
Line 75
```markdown
- [ ] Validate immutable source backing/identity/ranges, actual producer and
  TeacherSpan/SSA/state joins, ordered matrix segments and complete outputs.
  Descriptors and folder names mint no source owner, root or native permit.
```
Line 78
```markdown
- [ ] Qualify CPU, CUDA, HIP and Vulkan independently using actual original
  source and the selected compiler/SDK/driver/device/source/ABI identities.
  Exercise finite status, source refusals, cancellation, resource accounting,
  completion/fences, quarantine and healthy retirement. Keep gfx90c on hold.
```
Line 82
```markdown
- [ ] Qualify each complete model/checkpoint/profile/context against its pinned
  independent reference with declared model accuracy and state checks; operator
  fixtures do not fill missing model cells. Preserve failed/unsupported records.
```
Line 85
```markdown
- [ ] ROOT reviews assembled source, affected tests and final `scripts/check.sh`.
  Moving identical arithmetic changes source/type/binary/cache identity where
  applicable; do not attach old physical evidence to a renamed binary.
```

#### [.agents/plans/pipeline-composition/TODO.md](../../../plans/pipeline-composition/TODO.md)

Line 491
```markdown
- [ ] Extend qualified physical interop, other resident formats and
  broader shared host-visible GPU backing (device-write host read,
  foreign buffers/streams, aggregate UMA fit). General
  DAG/media/context authority, mixed backend/multi-source HF loading and
  pipeline transport activation remain unsupported. Continue source lifecycle/placement only through real
  consumers. Keep selected shape
  bands and typed ports, no naked
  scope or implicit retry. Contiguous text invocation/producer ports and the
  whole-text prepared boundary are implemented above; arbitrary explicit
  position tensors and host/IO effects remain unsupported. Extend
  stateful regions only with actual qualified state layouts/bridges:
  independent partial execution, committed-frontier conversion/recompute and
  arbitrary state schemas remain open. Native and captured consumers retain
  original source/numerical/state authority. Graph-only preparation may
  lower supported native semantic regions directly, without ONNX.
  Extend the bounded same-context CUDA managed-private/secondary-stream
  bridge only for real consumers: opaque external allocations, cross-device
  or cross-runtime transfers, other-backend completion and capture remain
  unsupported. No implicit copy/synchronization or independent publisher;
  no additional IR, allocator, scheduler or compiler framework.
```
Line 511
```markdown
- [ ] Keep external compiler integration and ONNX import out of the foundation
  dependency graph. The concrete MIGraphX/TensorRT direct-lowering adapters
  and optional graph import are tracked in
  [Phase 6](../FULL_IMPLEMENTATION_PLAN.md#6-optional-compiled-execution-providers--after-native-parity);
  do not activate them before the ordered native backend campaigns.
```
Line 525
```markdown
- [ ] Finish remaining qualifier/fault and captured testcase dispatch boundaries
  across model/GDN/native paths. Parametric GDN source proof/design is ready;
  actual runtime implementation and source/state/physical validation remain.
```
Line 537
```markdown
- [ ] Extend source-bound .8B qualification to fresh47–50-token prompts, genuine
  long contexts and original BF16 CPU/HIP/Vulkan routes. Existing cached
  frontiers48–50 and source fixtures do not establish those capabilities.
```
Line 540
```markdown
- [ ] After source-bound correctness and legitimate source access: current
  independent B4 physical/CPU suite, then optimized release +quiet same-attempt
  C16 for both small models; then trusted x2 original27B full-window capture
  under its remaining gates. [l5 benchmark container termination](../cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
  now has a supported cleanup-escalation inference; historical signal/OOM proof
  remains unavailable. No failed scope or capture gate is waived.
```
Line 549
```markdown
- [ ] Natural independent-reference and explicit Gemma row-hit/transfer scopes;
  no public serving, current source21 x2, general-fit or performance grant.
```
Line 558
```markdown
- [ ] Map each applicable strategy to existing primitive→model operation→family→
  model/profile owners: shared matrix storage/layout, compact outputs, prepared
  recipes, temporal work, pages/COW/prefix, graph ownership and target verifier
  once; Qwen GDN/state and Gemma PLE/KV-sharing/liveness select eligibility.
  No second registry/IR/runtime or per-token feature search. Reuse map/callers,
  source/math/backend/phase limits and complete costs precede profile selection.
```
Line 564
```markdown
- [ ] Preserve distinct numerical strategies: source113 CPU-order BF16 versus
  BLAS/TensorCore/split-K, packed casts and explicit lossy codecs. A common
  operation does not share its source permit, arithmetic grant or StateRoot.
  Genuine N1→B4 cross-width diagnostic first differs at QKVZ2; GdnOut7 has a
  separate projection difference even with exact input. Original same-prior B4
  comparison now passes all15transitions/30plain+observed/fullstate/fullV/24sums/
  natural bits, with genuine HTTP N1→mixedB4/refill separately exact. Explicit
  compositional proof, not an independently generated original public trajectory
  or universal N1/B4 bit equality. Preserve distinct strategies/source permits;
  no production reference imports, weakened limits or cross-width grant.
  Astra contract review.
```
Line 575
```markdown
- [ ] Use temporal/ragged pipeline liveness for Gemma E2B/E4B shared-tail fast
  prefill; retain requested prompt logits/taps and every future KV dependency.
  It is inapplicable to12B/26B/31B. Request B4 is not temporal prefill.
```
Line 578
```markdown
- [ ] Adopt source-bound phase selection for2B cachedB4 through the existing
  family/native adapter: one selector governs geometry/storage/inventory,
  native/GDN/RMS definitions, readiness, input admission and scheduler. Genuine
  N1prefill/partialfallback; unsupported2BinitialB4 refused before preparation.
  Derive width4 root18 from actual8current+4candidate+2Pending+2snapshot+
  2displaced, preserving sole retained capacity and physical readers. Exact
  selected-phase costs within existing4608MiBprovider+512backend/4GiBHOST;
  authentic2B native/RMS/catalog and same-prior numerical proof required.
  Guarded source13 adoption now includes the shared model foundation and2B
  specialization together. Authentic CPU inventory/reopen reports root18,
  fullhead1,017,118,720B, provider upper4,767,472,640B and HOST4,080,276,698B;
  remaining64,365,568B/214,690,598B respectively. These are complete source-derived
  bounds, not themselves GPU evidence. Optimized13 CLOSED0; original19physical
  scopes and genuine2B15transition trajectory/export/healthyretirement PASS.
  Original2B SAMEPRIOR30plain+observed/8112sections/fullstate/fullV/natural bits
  now exact; first newcached fault fails an unchanged compound retention check,
  last2faults unrun. Fixture-only14 logs full actual snapshots without relaxed
  checks; API/HTTP/timing/full assembled acceptance remain held.
  Astra architecture verdict.
```
Line 609
```markdown
- [ ] Implement the Astra next-native redesign
  through Sol HIGH: source-neutral physical owner plus source-bound services,
  same envelope/queue/ledger/fence, exact model sub-admissions and independent
  source/close/reload lifetimes. No per-model bootstrap/cap increase or source
  equality weakening. Source work isolated while frozen single-source Gemma
  actual qualification and binder316 checks continue.
  Physical13 now integrated MAIN/ISO345 with guarded original parents/modes/
  README; logical564/provider+default strict PASS, Astra architecture accepts/no
  concrete must-fix. Original local required release/full both-model CUDA/state/
  fault/API checks PASS; x2 native3/portable6/rawtransport12 and corrected shared4
  HIP/Vulkan healthy/unknown PASS. Fixture Oracle shadow aliases corrected only;
  production unchanged in345v3. Interrupted original controller and missing
  local13 closure preserved separately from successful fresh replay. Final gate
  pending after coherent contributions; measured release remains316.
```
Line 623
```markdown
- [ ] Extend the original HIP actor's bounded prepared-set lifecycle for multiple
  independently source-bound models on one physical owner. Current actor
  deliberately refuses a second live set/legacy/graph; shared admission alone
  does not grant simultaneous Gemma/Qwen native execution. Preserve exact source/
  arithmetic/specialization identities, original envelope/global fence and actual
  per-set module/flight retirement. No learned payload sharing by code identity.
  Astra selected seam:
  nonzero never-reused logical StreamId through all compile/cache/IO/driver joins,
  immutable source-service Client including internal enqueue paths, maxphysical
  streams1 retained. Cold32/64/32GiB provider/device/host remains a candidate;
  derive quotas from complete costs before bootstrap. The earlier two12GiB
  draft must not force Gemma's resident projections back to streamed storage.
  Current candidate Qwen12GiB/Gemma16GiB plus one4GiBcontext fits the32GiB
  provider envelope arithmetically; complete host/init/scoped-key peaks remain
  to qualify. Qwen9,917,743,073B is model-only; Gemma13,174,234,632B plus the
  shared context gives27,386,945,001B before new metadata. No duplicate context
  subtraction, live cap growth or optimistic compiler-host release. Sol HIGH
  implements; actual multi-set remains open.
  Concrete ABI review:
  private scoped key nests the FULL original KernelId; bounded full-Eq routing
  reaches actual driver lookup despite Command dropping logical StreamId.
  Fixed SingleCompat/Scoped mode preserves original callers without fallback
  mixing. Per-set source/module/admission and global unknown fence remain.
  Astra HIGH draft-source/API review
  approves the bounded direction: shared-only Qwen reload after actual final
  reader/native/service retirement; exact pinned-client preflight with a cold
  Arc/Weak identity, without cache backedges. Sol implements both corrections.
  Cold full-Eq routes and actual family consumers were inspected; completed
  fixes, full costs, checks and two-source physical lifecycle remain unqualified.
  ROOT reviewed the complete scoped-source delta and compiler successor: Shared
  retains up to three admitted8GiB compiler leases on the original persistent
  context (two initial sets plus one reload), including cancelled attempts; model
  unload gives no compiler-cache credit. Reserve before queue submission so a
  fourth ordinary refusal cannot fence a healthy sibling. SingleCompat keeps its
  existing policy. Conditional complete HOST upper33,668,886,252B includes two
  scoped-metadata maxima and128MiB fixture allowance, leaving690,852,116B under
  fixed32GiB; actual costs/fit and two-source lifecycle remain open. Grouped
  GPU-free successor checks run separately; no physical or performance grant.
  Compiler lifetime correction.
  Frozenv4 whole7stage CPU unit now PASS: all3strict,171resident/12core/7compiler
  tests and2actual-type source-expression controls. Actual compiled scoped metadata
  is observed per set and joined exactly, not inferred as a residual. Corrected
  fullHOST upper34,205,757,164B includes separate512MiB supervisor, leaving
  153,981,204B under32GiB; startup checks actual coldplan+fixture+controller.
  ROOT complete source/control/owner review; isolated x2 optimizedbuild active,
  genuine same-actor healthy reload/globalunknown cases still pending.
```
Line 669
```markdown
- [ ] Record Qwen27B's one family traversal through the existing backend/plan
  with explicit MKL arithmetic revision,112logical domains/128ordinary planes/
  fullConv4, before native/multi-model serving. Current scalar-exp/H16/short-HF
  binders refuse; accepted CPU INITIAL1→cached1 proof cannot grant their reuse.
```
Line 674
```markdown
- [ ] Qualify the integrated `TextCallGeometry` extraction and actual Gemma
  consumer. It separates source-bound call metadata from model geometry and
  finite numerical/backend eligibility; six copied-core tests pass only.
```
Line 677
```markdown
- [ ] Move remaining closed family builders/geometry out of core after generic
  semantic consumers migrate. Separate family, numerical and implementation
  identity; retain explicit rounding/reduction contracts and actual shape gates.
```
Line 680
```markdown
- [ ] Use one prepared-model serving adapter for validation/session/accepted
  step/committed output/cancel, retaining the original router/workers/roots.
```
Line 682
```markdown
- [ ] Implement sealed NativeCohort in the SAME node loop: authentic perrow
  record/runtime/prior/candidate/borrowedphase joins through validation, View/
  storage/finite certification and terminal grouped proposals, original physical
  cohort flight/Ready and single all-or-none publisher. Physical188/376 is an
  explicit request axis, not temporal tokens. Call-local body and enforcedmax8
  sessions preserve22root bound. Actual canonical47B4 source discovery passes;
  complete native arguments and genuine Rust188prefill→same-rootB4 remain open.
```
Line 689
```markdown
- [ ] Share immutable recipe/topology/SSA/storage/native candidates inside the
  existing record API; bind small source-issued invocation/root/phase data late.
  Current percall record charge4MiB must not multiply into permanent Bplan
  rebuild/hash overhead. No new template IR or firstrow provenance shortcut.
  Sol18 now integrated MAIN/ISO314selected source paths; Astra HIGH completed
  architecture-only review and accepted with no must-fix. Source/profile/shape
  cache40 retains original host charges; topology/source semantics Arc-shared,
  actual operation/provenance remains invocation-local; warm bind outsideMutex.
  Per-call record bound512KiB, conservative fullcache160MiB. Core201/Qwen87/
  GPU549/default+provider strict PASS. Original source/site/native validation and
  wrapper allocations remain. Both models' complete actual CUDA/state/fault/API
  plus streamed2B faults PASS; .8B quiet C1+70.73%/C4+28.81%/C8−2.58%, singlepass.
  Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/269suites/allchecks;
  314sourcepaths/rootREADME unchanged. No zero allocation/general pipeline claim.
  Architecture review.
  Residual Sol8 binder now integrated MAIN/ISO316: concrete existing ColdModel
  cache40, genuine invocation validation outside lock, original retained
  witness/site charges512KiB each +64KiB owner. GPU551/provider+default strict
  pass; original joint release and both models' full real source/state/fault/API
  plus streamed2B faults PASS. Quiet .8B C1+78.62%/C4+26.67%/C8−1.09%, singlepass;
  six original owner closures healthy. Final isolated gate16 PASS1752Rust/0failed/
  89ignored/269suites/allchecks;316sourcepaths/rootREADME unchanged. Astra
  next-native pass is architecture/planning only; Sol HIGH applies the redesign.
```
Line 712
```markdown
- [ ] Before Gemma HIP merge: retain authentic source/snapshot lifecycle through
  native unknown/retirement; unsafe lowlevel boundary with one validated safe
  facade caller, no safe Any-owner proof. Keep fixed hardware/context/compiler/
  module policy in shared backend preparation. Sol44v5 implements these Astra
  corrections and complete source/state/lifetime qualifier in donor; reachable
  strict/source tests pass. Original frozen MAIN314+44 on x2 now passes full
  seven-case/all35/state/fullV/natural/lifetime matrix and fresh actual unknown
  retention. Guarded Gemma44 integrated MAIN/ISO343; successor shared physical
  owner/serving/performance stay unqualified. Prior316 final gate16 passed;
  next assembled gate follows coherent successor/affected physical checks.
```
Line 722
```markdown
- [ ] Demonstrate one forced ordinary versus optimized region/profile slice
  with joint liveness/observers and device-resident typed stage edges. Build on
  existing region metadata and physical lowering, without a universal framework.
```
Line 725
```markdown
- [ ] Later multidevice/MoE reuse: source/range/codec identity separate from
  physical slot/generation/placement; pin queued/captured/inflight readers,
  charge migration old+new/staging, preserve fairness and complete root shards.
  Backend tuples qualify CUDA/HIP/Vulkan separately. No current sparse,
  distributed or media execution claim follows from this review.
```
Line 741
```markdown
- [ ] Carry eligible stage outputs through typed leased device bindings with
  source/profile/root, owner/device/context/generation/range, layout/extents,
  access and actual producer dependencies. Stage boundaries alone introduce no
  host return, serialization, allocation, payload copy or synchronization.
```
Line 745
```markdown
- [ ] Prepare cross-stage resident handoff, device chains/graphs, exact fused
  regions and explicit bridges through existing ports/providers; force the
  accepted decomposition for comparison. Resolve finite compatible candidates
  outside the hot loop; no new interpreter, tensor runtime or execution IR.
```
Line 749
```markdown
- [ ] Plan joint placement/layout/liveness and admitted scratch/graph/staging
  across eligible producers and all consumers. Qualify caller-owned native
  component buffers and stream hooks; expose hidden pools/copies/waits and
  retain cases where a copy or smaller region improves complete-task cost.
```
Line 753
```markdown
- [ ] Keep qualified intermediates, model state and compact generation feedback
  on device. Use real event dependencies and bounded control/status transfers;
  preserve sampler/grammar, context grants, independent model publication,
  cancellation/fairness and output-credit boundaries. Require typed trained/
  codec bridges between models; graph composition does not erase host decisions.
```
Line 758
```markdown
- [ ] Explain and attribute each required materialization/copy/readback/wait and
  graph split. Compare forced ordinary, resident-chain, graph and fused paths
  under the same numerical/approximation contract, source and output consumers.
```
Line 761
```markdown
- [ ] Prove zero intermediate H2D/D2H payload traffic and no stage-only host wait
  on a qualified compatible fixture; test incompatible bridges/refusals,
  tails/ragged/multiple-consumer/debug/alias, cancel/backpressure/reload and
  unknown completion. Separately qualify trained complete-task results and
  actual physical peak/tails; start NVIDIA, then Strix Halo, without assuming UMA
  implies zero-copy. Appropriate real-source/physical and full check.sh gates.
```
Line 773
```markdown
- [ ] Support explicitly approximate profiles beyond derived weight precision:
  declared methods/ranges, changed semantics, held-out quality limits and
  permitted adaptive choices; separate variant correctness from original-model
  fidelity. Bind effective variant/state formats into cache/snapshot/graph keys.
```
Line 777
```markdown
- [ ] Permit interchangeable allocator/pool, provider, codec, scheduling,
  residency and transfer implementations under the original ownership spine.
  Define replacement boundaries and old-allocation retirement; test old/new
  coexistence, failure, graph readers, cancellation and unknown completion.
  Replace/rebuild unsuitable modules when real implementations justify it.
```
Line 782
```markdown
- [ ] Resolve one shared versioned configuration visible to participating
  modules, with explicit local overrides, bounded operational observations and
  explainable choices. Existing coordination admits joint batch/graph/draft/
  prefetch cost; test conflicts, stale observations and reload boundaries.
```
Line 786
```markdown
- [ ] Apply audited MIT/Apache static-native reuse first to every implementation
  and harness; otherwise directly port the smallest useful implementation and
  fixtures, establish faithful behavior, then integrate through our contracts.
  Preserve upstream notices; no Python/PyTorch production runtime is implied.
```
Line 790
```markdown
- [ ] Consolidate profile/phase/backend equivalence acceptance: solo/concurrent,
  B1/batched reorder/refill, draft off/on/every keep, fresh/restored/COW,
  ordinary/graph/fused and contiguous/paged. State required bitwise/error/
  distribution/changed-semantic relation; reject incompatible combinations.
```
Line 794
```markdown
- [ ] Exercise the first useful region/profile with one reused or ported
  component and the native correctness harness; preserve the baseline, complete
  state/physical gates and measured complete-request results. New abstractions
  must not delay current parity or require a second execution stack.
```
Line 806
```markdown
- [ ] Define primitive semantics separately from their kernel implementations;
  typed ports/shapes/source/numerical policy and declared state/read/write effects.
```
Line 808
```markdown
- [ ] Define a pipeline node that may reference a bounded subpipeline: one
  inference's operator/kernel regions and compound multimodal task stages use
  consistent composition laws while retaining their distinct value/frontier types.
```
Line 811
```markdown
- [ ] Define immutable profiles combining named pipelines and permitted source/
  arithmetic/workload/placement strategies. Separate defaults/preferences from
  non-overridable source, authorization, physical and completion requirements.
  A saved profile is not a live SourceIdentity, Ready or allocation permit.
```
Line 815
```markdown
- [ ] Compile hierarchical views into existing semantic/physical plans; legal
  flatten/in-line/out-line, exact region replacement, prepared shape selection,
  graph replay and optional fused kernels. Preserve two enduring representations,
  no new interpreter/runtime/model loop/allocator or per-token plan search.
```
Line 819
```markdown
- [ ] Specify child-region effects/exports, alias/liveness after fusion, late
  source/root/epoch/generation binding, cancellation, backpressure and completion.
  Inner mathematical regions prepare; original session writer publishes once.
  Compound task boundaries must not imply global rollback of already committed
  model/media stages or allow recursive independent publishers.
```
Line 824
```markdown
- [ ] Profile examples: resident interactive, concurrent throughput, long/shared
  prefix, memory-bounded dense27B; future sparse/derived-precision/media/distributed.
  Mark prerequisites, conflicts, unsupported/fallback and actual qualification.
```
Line 827
```markdown
- [ ] Compare minimal efficient kernel paths with ordinary decomposition and
  captured schedules; retain cases where fusion loses occupancy or overlap.
  Distinguish semantic nodes, submissions and actual device kernel invocations.
```
Line 830
```markdown
- [ ] After parity and matched baseline, measure source-only preparation
  (e.g. exact gamma widening/shift) and legal normalization-region fusion as
  early candidates; preserve casts, original model ownership and admitted bytes.
  Compare complete-request cost and actual dispatches before promotion.
```
Line 834
```markdown
- [ ] Review extension drills for a new primitive/model/provider/task without
  unrelated scheduler/API changes; define exact-source/all-state/physical and
  complete-request performance gates before implementing these abstractions.
```
Line 1150
```markdown
- [ ] OSS release/distribution naming and "latest" pointers remain
  observational until an exact immutable source and codec version is bound.
```
Line 1152
```markdown
- [ ] Remote routed pipelines/peers, encrypted hosted gateways and
  implicit zero-copy cross-device are not enabled by source-free shapes.
```
Line 1167
```markdown
- [ ] Connect authenticated application/conversation history providers to
  ContextOwner, with durable and revocable grants, owner-authenticated
  tenant+application+session identity, event/graph epoch binding to the
  existing TaskCoordinator and physical memory/residency admission. Wire
  source-real calibrated NanoJev/other decision heads and streaming media
  A/B tests before enabling an actual context-fed ASR/translation router.
  Do not infer inference support from the in-memory source fixture.
```
Line 1175
```markdown
- [ ] Source execution: bind actual learned model, tokenizer, processor
  assembly and port formats in original ModelCatalog/TaskDriver before
  enabling any pipeline run or route listening.
```
Line 1179
```markdown
- [ ] Single-process multi-model scheduler: immutable source residency,
  exact shared instance reuse/replicas, typed cross-model buffer leases,
  physical ready fencing, bounded ingress/admission/cancellation and
  model-specific batch/fairness. One TaskCoordinator publishes StateRoots.
```
Line 1184
```markdown
- [ ] Pipeline runtime/hot reload: per-session model identity, graph generation,
  buffered media/source epoch, legal stage yields, failure rollback and
  atomic route transition. No stale audio, image or cross-tenant leakage.
```
Line 1188
```markdown
- [ ] API serving: explicit auth/bind/route config and tested OpenAI
  chat, ASR, TTS, images; SSE/WS/WebRTC soft-realtime with content/size
  bounds and accurate NOT IMPLEMENTED capability reports until qualified.
```
Line 1192
```markdown
- [ ] Context-aware source-real voice pipeline: stage-specific ASR prompt/
  vocab support or separate contextual transcript reranker, acoustic-first
  diarization and source-preserving contextual translation. Implement
  prior-committed same-session snapshot freezing, cancellation epochs,
  explicit consent, redaction, bounded history and no unauthorized
  cross-user disclosures.
  A/B compare WER/CER/DER/translation adequacy/latency for context
  ON/OFF; never override contradicted acoustic evidence. This does not
  follow from shape validation.
```
Line 1202
```markdown
- [ ] Actual staged ASR + diarization (speaker-tagged timestamps), ASR
  -> Qwen -> TTS one coherent command; audio sample clocks/codebook
  playback/VAD/barge-in and image latent/complete preview frames with
  backpressure. Validate codec/latency/source on real media hardware.
```
Line 1207
```markdown
- [ ] Optimize model execution: Qwen3.5 2B, Qwen3.8 27B
  resident+SSD, Gemma E2B/26B/31B, then Qwen Flash-Next QSA/GDN/MoE/
  learned n-gram embeddings/MTP and separate speculative n-gram/draft,
  with measured model-real speed/quality/physical safety gates.
```
Line 1212
```markdown
- [ ] Complete remaining exact Q2/Q3.x/Q4 quant source pipelines,
  full native image/audio/NeMo assemblies, token/codec quality and
  range/resume/cancellation before declaring "all models supported".
  Keep DeepSeek V4.1 Flash and GLM5.3 Flash strictly pipeline-only now.
```
Line 1217
```markdown
- [ ] Trained and streaming multi-model parity, real media correctness,
  device completion, SLO/fairness and zero-copy lease gates are owned by
  the model-execution/serving/multimodal/memory TODOs above.
```
Line 1224
```markdown
- [!] HIPv4 first healthy57492 refused before child/model/GPU at old-Q import receipt schema; actual source/binary/owner closure preserved, no inference result. Controlv5 real metadata-only preflight accepted both actual receipt schemas but independent review found missing finalizer import alarm_until; distinct control-only successor required before fresh actual serial cases. No source rebuild/import/copy/download needed.
```

#### [.agents/plans/platform-and-release/TODO.md](../../../plans/platform-and-release/TODO.md)

Line 12
```markdown
- [ ] Owner23Oct: bring Vulkan execution to CUDA feature/correctness parity;
  use ROCm/HIP for AMD including pvl-x2 gfx1151. Vulkan source catalogue
  landed in `19ff059`; the real offline build PASSED on x2 25Oct (v-build,
  1,006.6s, three artifacts) and v-admin/v-bootstrap closures are green;
  V cases are blocked on the v-resident validator/producer field fix
  (PM handoff §2.3) — no Vulkan parity or performance claim yet. Reuse existing physical
  identity/arbiter/service/queue/quarantine. Separate compiled, available and
  qualified source/layout/math capabilities; refuse before allocation/launch
  when unsupported. Preserve gfx90c launch hold and source/SDK acquisition rules.
```
Line 21
```markdown
- [ ] Apply the owner-approved [static-native reuse/direct-port rule](../pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md#reuse-first-across-all-implementations-and-harnesses)
  to all implementations and correctness tooling: exact MIT/Apache file and
  transitive license/NOTICE review, suitable Rust/static C ABI library first,
  otherwise faithful smallest-component port with attribution and fixtures.
```
Line 25
```markdown
- [ ] Prove actual final binary linkage for selected reused components across
  supported targets: native toolchain and ABI/error/thread/allocator boundaries,
  no accidental Python/PyTorch/foreign-server runtime, declared optional device
  interfaces, native fixture/diagnostic support and feature-isolated packaging.
  Statically linked components do not alone prove the entire binary is static.
```
Line 30
```markdown
- [ ] Verify shared effective-configuration explanation/revision handling and
  replacement compatibility across allocator/provider implementations; preserve
  original resource/session/completion authorities and old-reader retirement.
```
Line 33
```markdown
- [ ] Generalize the working typed forward plan into verified effectful semantic regions/task control, closed provider substitution, bounded shape/kernel caches and explicit command/resource legality; no new persistent IR/runtime without a real need.
```
Line 34
```markdown
- [ ] Prove artifact→model→compiled task→coordinator→output and explain-plan for supported tasks, including source-qualified preselected fallback and no selected-GPU-error CPU substitution.
```
Line 35
```markdown
- [ ] Run extension drills for one stateful semantic op, device/provider, non-token TaskProgram, quant/storage/API adapter and optional ParameterVersion/TrainStep seam; future training is not thereby implemented.
```
Line 36
```markdown
- [ ] Finish per-file source/model/license/NOTICE/SBOM policy, malformed-input fuzzing and ownership/security review, authenticated APIs/private caches and qualified driver/device safety.
```
Line 37
```markdown
- [ ] Verify Nix/module/native/cross packages and installer/release behavior on actual Linux/Windows/macOS target access; packaging definitions alone do not prove platform support.
```
Line 38
```markdown
- [ ] Maintain minimal/default/composed CPU-free feature isolation, one lock/version authority and truthful unsupported capability behavior.
```
Line 39
```markdown
- [ ] Gate bounded compiler/autotune/AOT caches by source/device/driver/shape and retain negative candidates; no unbounded first-request search.
```
Line 40
```markdown
- [ ] Complete reproducible/signing/release policy and fair model/task/quality/performance matrices with cold/warm, p50/p95/p99, memory/energy and uncertainty. Push/tag/release remain separately authorized actions.
```
Line 41
```markdown
- [ ] Demonstrate compatibility/invalidation of operator/task/state/plan caches and bounded change radius before broader platform claims.
```
Line 43
```markdown
- [ ] Before a true zero-copy strided View is enabled, validate contiguity against stored value provenance and test public PlanValue retargeting. Current View physically materializes dense output; retain cached-element and dynamic range guards.
```
Line 44
```markdown
- [ ] Preserve one GPU-library service/queue/quarantine owner and cold generic-plan admission through packaging changes; verify actual final downstream links, not only compiler/type checks.
```
Line 105
```markdown
- [ ] Future all-backend distributed native artifacts: qualify toolchain,
  runtime library availability, target linkage and installer authenticity
  independently of the existing portable CPU releases; no silent change to
  those release definitions or claim of cross-target execution.
```
Line 110
```markdown
- [ ] Qualify all six [CPU release definitions](../../../docs/DEVELOPMENT.md#cpu-cross-release-definitions) with actual target execution, installer checksum/version/refusal cases and platform signing/authenticity policy. Build definitions and same-host checks do not establish other-target support.
```
Line 111
```markdown
- [ ] Test enabled NixOS service lifecycle and runtime-secret handling after serving is implemented; the currently disabled service definition and module evaluation are not a running-server claim.
```

#### [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../../../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)

Line 1030
```markdown
- [ ] **Baseline/profile integration:** freeze the actual source/profile and
  existing contiguous/B1/batched results. Preserve the accepted llama.cpp
  regression lane; qualify new vLLM profiles against their own pinned source.
  Reject wrong profile/source/schema/page generations before device access.
```
Line 1034
```markdown
- [ ] **Allocator/COW:** test full/partial/tail pages, randomized physical block
  mapping, reference counts, simultaneous forks/readers, repeated reuse and
  exhaustion. Charge peak live+candidate+metadata bytes and verify final
  release or intentional quarantine under actual completion.
```
Line 1038
```markdown
- [ ] **Paged kernels:** compare independent contiguous reference, B1 and native
  batches at page_size-1/page_size/page_size+1 and multi-page boundaries;
  include asymmetric heads/positions. Poisoned inactive tails must be masked
  or rejected according to the profile contract. Compare full affected tensors,
  logits and all required state, followed by another token.
```
Line 1043
```markdown
- [ ] **Hybrid prefix reuse:** compare cache-disabled replay to miss/partial/full
  hit and forked continuations. Include KV hit with missing recurrent checkpoint,
  mismatched numerical profile, source/template/adapter and unauthorized tenant;
  invalidate stale epochs and corrupt/incompatible restore inputs safely.
```
Line 1047
```markdown
- [ ] **Real model composition:** both approved .8B/2B sources, full248320 logits
  and all42 domains, initial/continued-prefill to decode, repeated turns,
  B1/B2/B4/B8, row reorder, refill and canceled neighbor. Original27B/all112
  remains a separately admitted later gate, not implied by small-model success.
```
Line 1051
```markdown
- [ ] **Physical failures:** cancel before submit, in flight and after Ready
  before commit; abandoned candidates, stale roots, pressure, delayed/unknown
  completion and graph-held pages. No partial root publication, premature free,
  stale page reuse or clearing quarantine without separately approved recovery.
```
Line 1055
```markdown
- [ ] **Worker/HTTP:** real JSON/SSE, raw token IDs, text/usage/EOS/finish, aliases,
  staggered arrivals, slow/disconnected clients and refill. Check independent
  roots, fairness, bounded queue/output credits and actual owned retirement.
```
Line 1058
```markdown
- [ ] **Phase acceptance:** relevant source/state/cancel/physical tests, strict
  checks, both approved original release parity routes and the complete isolated
  gate from AGENTS.md. Compilation, mocks and documentation cannot close these.
```

#### [.agents/plans/serving-and-speculation/TODO.md](../../../plans/serving-and-speculation/TODO.md)

Line 215
```markdown
- [ ] OA-6 final trained-model acceptance: authorize/acquire only pinned
  MiniLM-L6-v2 original Safetensors (~90.9 MB) and exact config/tokenizer/
  vocab/module closure, qualify actual learned vectors and tokenizer IDs
  against independent reference and real memory/cancellation. Bind
  qualified built-in loader/public eligibility and rerun actual SDK.
  No fabricated embedding or separate execution owner. OA-6 remains open.
```
Line 262
```markdown
- [ ] Remaining OA-7: natural speech/general quality qualification before
  built-in production model promotion; synthesis/streaming only actual
  supported capability, no new model acquisition without authorization.
  No second source/runtime or fake text.
```
Line 271
```markdown
- [ ] OA-8 actual generation/edit/variation: no eligible approved learned
  generator found in visible existing source inventory. No acquisition.
```
Line 283
```markdown
- [ ] Remaining OA-9: additional actual qualified modes only; no implicit
  streaming ASR/voice from finite speech, no audio/tool/VAD simulation
  or WebRTC claim. Then OA-10 applicable endpoint matrix/SDK/lifecycle
  closeout with explicit missing capability rows.
```
Line 300
```markdown
- [ ] Independent qualified model/media expansion remains in owning
  queues; do not block ordinary supported text serving benchmarks on
  unauthorized acquisition or unimplemented capabilities.
```
Line 331
```markdown
- [ ] Fresh paired 27B C1 and full assembled gate completion
  (P3C timeout at serving-only rebuild, 1785/0/97, 237 suites);
  temporal/state/paged/prefix work belongs to measured Phase3.
```
Line 349
```markdown
- [ ] Phase 3 fresh matched optimized ROCm/vLLM original-source
  0.8B/2B/27B campaigns; L5 authoring, X2 execution only. Missing
  media/encoder qualification remains separate, no acquisition.
```
Line 512
```markdown
- [ ] Full isolated check.sh proceeds through CPU Clippy but stops at
  cache_prepare::role_and_staging_admission_fail_without_model_source_allocation
  (expected Error::Limit assertion). Investigate this separate CPU cache boundary
  before claiming the full gate. CUDA physical provider/correctness unchanged.
```
Line 650
```markdown
- [ ] Next HIP priority: localize shared prefill device costs after tiling.
  Keep actual shared composition; target remaining private GDN/conv/attention
  or projection throughput where measured. No speculative selector machinery
  or fixture proliferation. Restore unavailable pinned vLLM closure separately
  for fresh paired runs; no acquisition/repin merely to benchmark.
```
Line 655
```markdown
- [ ] Parallel CUDA correctness unit: localize and fix the deterministic C4/B8
  identical-lane divergence before using wider CUDA throughput as accepted evidence.
  The existing population benchmark is the reproducer; do not add a fixture corpus.
```
Line 658
```markdown
- [ ] After each coherent fix: rerun only the smallest real-model cells needed to
  prove correctness and compare against CURRENT_BASELINE. Prefer measured hot-path
  work over additional evidence administration.
```
Line 725
```markdown
- [ ] Treat X2 as a **shared physical resource**, not an exclusive test card.
  Record VRAM/KFD state before each run, execute only when the requested workload
  fits the currently available capacity, and verify only ZeroGravity's incremental
  process/VRAM/queue delta retires afterward. Existing KFD owners/VRAM remain
  other-workload baseline. Never reset/reclaim/restart/kill those owners merely to
  create an empty GPU. Missing27B/populated1K/2K references remain a separate
  numerical-acceptance blocker. **20 Nov update:** a near-empty274,448,384B/0% X2
  baseline was available and exact-current source plus the accepted private child-net
  wrapper were prepared successfully, but both installed clr7.2.4 closures fail
  `dlopen` because their LLVM22 requires GLIBC_2.44 while the current locked shell is
  glibc2.42. No HIP allocation occurred. Treat X2 ROCm model execution as environment-
  gated until that closure is repaired; do not weaken isolation or substitute SDKs.
```
Line 737
```markdown
- [ ] L5 remains the source/repository authority. X2 is execution/testing only and
  must be synced to the exact current l5 `main` before physical work; do not push
  merely to transfer local commits.
```
Line 743
```markdown
- [ ] Finish ordinary correctness on `pvl-l5` CUDA `.8B`/`2B` through genuine
  active-context fit, and `pvl-x2` ROCm `.8B`/`2B`/`27B`. Current finite
  references/capacity checks do not fill missing routes or populated contexts.
```
Line 746
```markdown
- [ ] Qualify real C1/C4/C8/C16/C32/C64 scheduling, independent state, faults
  and shutdown; place higher concurrency on capable hardware, especially x2.
```
Line 748
```markdown
- [ ] Then optimize and execute every feasible matched vLLM cell under the
  [expanded campaign](BENCHMARK_CAMPAIGN_2026-10-27.md). Per-run wins are the
  goal; preserve losses, active/offered widths and resource asymmetries.
```
Line 751
```markdown
- [ ] Use x2 resources as needed; continue without routine permission prompts.
  Only consequential external dependencies/decisions justify stopping to ask.
  This supersedes the earlier blanket benchmark deferral, not correctness gates.
```
Line 761
```markdown
- [ ] Owner resumed. Owned GEMM/RMS/rotary/attention now pass exact ordinary `.8B` cached47→50: full logits/all42/natural feedback and normal shutdown. Normal/fault lifecycle and final gate pass; long-active-context/2B numerical scopes need independent reference inputs; see [numerics](../numerics-and-context/TODO.md). Original cuBLAS private interface remains correctly refused; no alternate allocator or relaxed reference.
```
Line 762
```markdown
- [ ] Then exact ordinary cached47→50 comparison, real after-launch cancellation/fault/retirement/shutdown, admitted context correctness and assembled gate. Reference capture alone closes none of those gates.
```
Line 763
```markdown
- [ ] Owner30Oct: continue through Qwen ROCm (HIP) on `pvl-x2` now; do not wait on wider CUDA reference gaps. Needed approved2B/9B/27B downloads may use canonical XDG cache. No subagents or benchmark detour; serving remains disabled.
```
Line 779
```markdown
- [ ] Extend retained usage/timing for exact context prompt tokens and explicit
  provider-side prefill/first-token timing. Prepare strict canonical47, ragged
  47/57/62/67/72 and 512..32768 workload/lifecycle inputs under XDG state.
```
Line 782
```markdown
- [ ] After ordinary `.8B`/`2B` correctness, cached/fault/shutdown, long-context
  fit and final gate: execute one serial C1/C4/C8/C16, then admitted C32/C64 and
  context campaign with two balanced ABBA/BAAB repetitions; cold and warm stay
  separate. No 27 Oct timing has run.
```
Line 789
```markdown
- [ ] Replay applicable original-model/backend shutdown and fault scopes under
  their existing source/device gates before a benchmark qualification claim.
```
Line 985
```markdown
- [ ] Profile and fix the .8B gap first, then beat the same matched vLLM C1/C4
  baseline without changing source/quality/caps. Broader2B/C8/ragged/repeated
  timing deferred by explicit owner priority; no unnecessary baseline sweep.
  Resident-head candidate passes all40 actual numerical calls/unchanged limits
  and all five fault scopes after narrow verifier recognizer repair. Quiet
  host phase diagnostic8requests/64forwards exact: binding3.629112s/enqueue
  3.021396s, nestedHead0.005158s/zeroH2D/zero checkpoints; original owned closure
  clean. Follow-on host unit passes fresh40+all5faults/14metadata guards/API24
  per-provider exact; strict GPU Clippy PASS. Fresh unprofiled canonical wave8:
  C1 native9.7748 vsstock38.0061 tok/s (6.54748s vs1.68394s); C4 native9.7972
  vsstock49.1130 (6.53247s vs1.30312s). All32 offers/256tokens exact, actual
  peaks1/4, batchmax1, all original owners/source/EOF close. Preliminary one
  pass only; still3.89x/5.01x slower, no certified win. Combined CPU+phase
  diagnostic finds memcmp70.66% of532 user-cycle samples/0lost; actual process
  6.72user+0.66system over6.77396wall. Nested bind3.074109s/enqueue2.945825s,
  complete/readback0.149683s; Head64launches/zeroH2D/checkpoints. CPU fractions
  are not GPU or wall fractions. Investigate deep GDN static-source identity
  comparisons at their shared metadata owner; do not weaken equality/authority.
  Exact static-source equality now preserves all field/content semantics while
  bypassing same-pointer+length text scans. Metadata10/strictGPU Clippy/joint
  release PASS; frozen pair4 passes fresh actual matrix40/all5faults and matched
  API24/24 per provider, exact output/state/owner closure. Fresh unprofiled pair4:
  C1 ZG40.4089 vsstock37.0951 tok/s (1.58381s vs1.72530s), native+8.93%;
  C4 ZG39.2740 vsstock48.2272 (1.62958s vs1.32705s), native18.57% lower.
  All32/32 offers/256tokens exact, original owners/source/EOF closed. One
  preliminary pass, no confidence/tail/fullparity claim. Actual HF batchmax1;
  source-safe B4 integration is under separate investigation, not yet a causal
  percentage attribution. Subsequent pair5 residentembedding reuse passes
  fresh40calls/allfivefaults/matchedAPI24offers192tokens perprovider. Quiet
  C1 ZG48.9151 vsstock38.8841tok/s (+25.80%); C4 ZG49.9998 vsstock50.4721
  (-0.94%), all32offers/256tokens exact/allfour owners/sourceclosed. Native
 64roots=forwards=outputs/432steps perarm/peak1|4/batchmax1. Singlepass only,
  no C4win/confidence claim. Periodic146path MAIN↔ROOT convergence preserves
  parents/freshmtimes; assembled gate5 PASS1645Rust/0failed/86ignored/265suites
  plus complete scripted checks. Later common preparation/cache work requires
  its own assembled gate and fresh physical/API checks. Models parallel.
```
Line 1021
```markdown
- [ ] Remaining .8B C4 optimization: source-safe HF physical coalescing/batching.
  Current CLI rejects native_rows, HFloaded batchNone/native_batchfalse and
  worker excludes originalHF; existing B2/B4/B8 BatchProgram requires GGUF F32.
  Reuse root-cohort validation/publication, not incompatible math admission.
  Unchanged N1 completioncohort needs genuine private lanes or registered
  cohort epochs/status taps; shared RMS/value/readback reuse must await actual
  completion. True BF16 B4 needs its own typed arithmetic/source/state lowering.
  Existing genuine47/57/62/67 B1 prefills then four distinct cached frontiers
  provide strong mixed-row/current-root oracles without another capture; test
  row permutations/all24boundaries/all42state/fullV/F32/feedback/fault closure.
  This is source planning; no B4 implementation or causal gap percentage claim.
```
Line 1032
```markdown
- [ ] After source/state/natural-serving parity, execute established short
  C1/C2/C4/C8 comparisons with unchanged source/profile/EOS/caps and original
  lifecycle controls. Then apply measured substantial generic improvements and
  rerun those profiles before long contexts and dense27B. Research alone adds
  no throughput/TTFT/goodput result.
```
Line 1037
```markdown
- [ ] After the already authorized matched benchmarks complete, implement
  graceful cancellation plus explicit forced/immediate cancellation with bounded
  escalation deadlines. Add hooks for detecting stalled progress, repeated model
  loops and runaway CPU work; allow the supervisor to break them cleanly. Define
  request/session/model scope, cooperative drain versus forced termination,
  timeout policy and observability. Release GPU/native/source resources only
  after confirmed completion/termination; keep unknown work fenced/quarantined.
  Cover disconnect, stuck execution, timeout/escalation and healthy-survivor
  recovery with real physical tests. Owner directive22Oct: defer this extension
  until after benchmarks; it must not delay the active parity/benchmark path.
```
Line 1047
```markdown
- [ ] Compose stable leased rows/diff metadata, compact readout, qualified
  production graph regions, exact fusion and true temporal prefill inside the
  existing worker. Price extra graph pools/padding, output backpressure and
  prefill/decode fairness; unknown capture/launch completion cannot eager-fallback
  through a fenced service.
```
Line 1052
```markdown
- [ ] Extend full-state branch verification before any proposer: prefix0..K,
  target correction, all recurrent/conv/KV/indexer/draft/RNG/grammar domains,
  EOS/stop and canceled/stale epochs. Compare n-gram/Recall/suffix, compatible
  trained MTP/block drafters and K=0 using useful complete-cycle work, not assumed
  acceptance or source kernel counts. Keep explicit sampler/distribution profiles.
```
Line 1057
```markdown
- [ ] Retain profile/shape/layout/source/context-grant compatibility at every
  batch/prefix/graph/proposal boundary; dynamic policy chooses only already
  qualified compatible variants. The user-facing profile combines pipelines,
  while original roots, physical admission and actual completion authorize work.
```
Line 1074
```markdown
- [ ] Integrate both accepted GGUF/reference and newly qualified vLLM numerical
  profiles through the same session/worker/HTTP path. Bind profile/phase/schema
  to compiled plans and cache compatibility; reject incompatible state reuse.
```
Line 1077
```markdown
- [ ] Implement original-plan paged KV append and block-table QK/softmax/AV,
  preserving each profile's masks, positions, dtype/reductions and ownership.
  Qualify independent B1/B2/B4/B8, page boundaries and full logits/state;
  allocator/hybrid prefix/COW dependencies live in the
  [memory plan](../memory-and-streaming/TODO.md).
```
Line 1082
```markdown
- [~] Extend bounded refill/regroup into fair aged chunked prefill/decode
  scheduling; qualify actual multi-token temporal prefill separately from
  request batching. **15 Nov fair-interleaving sub-slice accepted:** the shared
  engine owns a bounded fair-round policy above existing source/phase wave
  formation. Every eligible decode row is selected first; young prefill is
  deferred without dropping its original state/source owners; after two complete
  deferred rounds the oldest prefill wave must make progress. Round admission
  requires enough logical-token credit for one maximum admitted prefill wave plus
  every active decode row and refuses invalid/unbounded age/budget controls before
  worker/session creation. Focused model-neutral coverage passes 18 wave tests and
  14 worker tests, including owner retention/age rotation; strict engine clippy
  and production `qwen35-cuda`/CLI checks pass. Physical unequal-arrival HTTP
  qualification passes both approved 0.8B/2B CUDA models: B is admitted only
  after A's first actual ID, the first shared B2 cohort is no earlier than A
  output index 4, both sockets remain drained, CPU IDs/text/usage are exact, zero
  failed/refused/cancelled/discarded work, and final device use returns 41MiB.
  The complete `scripts/check.sh` command set is terminal-green on this exact
  source under isolated `native-gpu`: formatting/architecture, full GPU feature
  boundary, CPU clippy/workspace tests, minimal/core isolation, cache/source
  reference, serving/lifecycle, acquisition, release/installer/shell/Nix and
  qualification self-tests all pass. The monolithic connector wrapper itself
  disappeared during ordinary cached builds on repeated attempts without a
  compiler/test error, surviving child, cgroup OOM event or GPU residue; do not
  relabel those wrapper attempts as passes. This fair scheduling sub-slice is
  accepted from the complete constituent gate results. The broader item remains
  partial. The reusable native B2/B4/B8 equal-chunk candidate chain executes
  2..32 host teacher tokens through private candidate domains, keeps original
  session roots unpublished until one final all-row Ready, aggregates
  state/logit/readback/dispatch receipts and publishes one logical root advance
  for the whole chunk. **15 Nov 0.8B B2 functional physical acceptance:** the
  retained small `zerogravity-gpu` qualifier is now `temporal_prefill`, shared
  across B2/B4/B8. B2 proves abandoned 4-token rollback, one-root 4-token state
  publication, one-root 2-token terminal greedy, CPU/B1/full-all42 exactness,
  exact producer and final reserved0. The actual production CLI HTTP path passes
  prompt10 as chunks4+4+2 with CPU ID264/text ` a`, usage10/1, exactly3 B2
  publications, zero failures/refusals and final41MiB.
  **15 Nov temporal production checkpoint:** original2B independently
  passes full B2/B4/B8 resident qualification with CPU/B1/all42,
  rollback/publication/greedy/producer exact and final reserved0; retained bytes
  are 1,589,873,428 / 1,833,045,908 / 2,319,390,868. Two unsupervised B4 runs
  disappeared before temporal work; a heartbeat-supervised run completed exactly.
  Signed `eaec62d` promoted B4 and signed `8e6f14d` promotes **B8**. Production
  HTTP passes original0.8B and2B B4 as three exact4+4+2 B4 cohorts/publications with mixed
  JSON/SSE CPU text/usage exact, zero failed/refused work and clean retirement;
  B8 passes the same exact production contract on both sources. Retained2B B2 HTTP
  also passes. B2+B4+B8 now all select temporal4 with equal-frontier prefill.
  One earlier supervised0.8B B8 attempt remains incomplete. Canonical
  release-profile B2 remains open after another heartbeat-supervised thin-LTO
  build disappeared during CLI compile/link before the test ran, without terminal
  child/Rust/OOM/Xid/residue evidence; do not loop it.
  **Paged-state phase:** `0027c28`/`54340a6`/`1eb6e0f` establish the logical
  table, finite resident page ownership and actual CUDA COW materialization.
  Signed `3ac2059` adds a typed `StateLayout::Kv` page representation plus
  bounded gather-to-contiguous adapter without selecting it in sessions. K/V
  tables have distinct compatibility identities and paired frontiers. Final-byte
  RTX3060 page-boundary proof uses BF16 row512/page4 and a 4-page cap:
  frontiers3/4/5 gather byte-exact to contiguous (dispatches2/2/4), 3->4 performs
  two COW copies, 4->5 shares full first pages/reuses backing, prior state is
  immutable, inactive tails zero, capacity refusal and final retirement pass.
  Lower materialization and submitted-unknown quarantine cells remain green;
  production `qwen35-cuda` composition and strict clippy pass. The implementation
  also separates pre-submit fresh-target validation from post-Ready candidate
  validation, a lifecycle bug found by the first physical boundary attempt.
  At `dc6a188`, canonical session selection was still disabled; that commit adds
  the missing GPU-only bridge needed for the later wiring:
  transient `ResidentPagedKvStaging` exposes the exact old
  `StateBuffers::Kv` ABI, and private page appends can scatter only new rows
  from contiguous candidate staging under the same original flight while COWing
  the partial prior tail from immutable pages. Physical prior3->candidate4 passes
  with gather2, prefix-copy2, scatter-COW2, scatter-append2, no host readback
  after input, exact parent/child bytes and full retirement. The retained boundary,
  materialization and unknown-completion cells plus production composition/clippy
  remain green.
  Signed `53336b3` now lands the canonical `Domain`/root substrate itself:
  `StateBuffers::PagedKv` is a marker, `Domain` retains the actual paged owner
  and exact page lease/generation cohort, validation checks the original
  `StateRequirement::Kv`/source/service/readiness contract, legacy/native
  consumers fail closed, and single-session commit uses the factored original
  publication sequence. Physical roots0->3->4 publish successfully with2 page
  owners per committed frontier, exact displaced parent bytes and final release;
  all prior paged cells plus production composition/clippy remain green.
  **Production selection remains open.** Admission analysis rejects the earlier
  two-staging sketch: paged committed state + full prior staging + full candidate
  staging becomes three state envelopes at full context. Signed `ef9e4d4` now
  lands the one-staging execution contract: `StateBindingMode::KvInPlace`
  requires exact same fresh K/V lease identities for prior/candidate, and the
  actual ordinary `KvAppend` emits zero preparation launches instead of
  zeroing/copying the already-gathered prefix. Physical base3/capacity8 pass
  preserves the prefix, writes the new row exactly, leaves the tail zero and
  retires staging; all retained paged cells and production composition/clippy
  remain green. Next replace ordinary root allocation with hybrid admitted
  vector/page/staging pools, then select the paged route.
  Signed `93468b1` closes the Ready/snapshot semantics first: paged snapshot
  reads are typed, ordered and valid-tail bounded; physical partial/full snapshots
  plus4->3->4 restore pass. Ready classification permits only exact initialized
  full same-plane/index current-root pages as inherited, so3->4 has2 Writes and
  4->5 has2 inherited+2 Writes. The new pure hybrid inventory plan proves
  vector-root + staging + page maxima fit the old roots*state_bytes envelope and
  refuses insufficient active-fork headroom or heterogeneous page geometry.
  At `93468b1`, production selection remained open with physical pool
  construction and explicit page policy still pending.
  Signed `cb57e1d` now constructs the actual vector/staging/page pool owner and
  source-owned installer. Physical vector4+staging1+page24 residency equals the
  old67584-byte root envelope exactly and retires to0. Initial hybrid roots are
  zeroed vectors + empty paged KV; candidate allocation intentionally refuses
  until a current-root-aware path exists. Stable compatibility IDs use explicit
  numerical tags and checked physical/slab/capacity packing.
  Signed `b9b04aa` now lands the one-flight current-root candidate path itself.
  One `HybridCandidateBundle` owns Vector candidate + complete staging + all KV
  append plans; exact access deduplication merges current Reads and submitted
  Writes; gather precedes the unchanged ordinary program, scatter follows it, and
  only Vector + fresh/COW pages are promoted. Paged Domains materialize only
  after Ready. Physical one-Vector/two-KV base3->4 passes with gather4/scatter8,
  five Ready outputs, exact canonical Ready order/frontier4 continuation/zero
  tails and final resident0. The exact-current eight-cell suite and production
  strict checks pass.
  Signed `1413f72` adds the explicit low-level CUDA source-state policy while
  leaving public/default serving Contiguous. Paged source loading now requires
  `Paged { page_tokens, max_append_tokens }`, B1, and bounded positive policy;
  inventory/runtime append bounds are enforced. Invalid paged/native/bounds
  policy refuses before source IO. The original-HF differential compares
  Contiguous vs Paged full-vocab/all42 at page-1/page/page+1/2page+1.
  The approved managed0.8B/2B cache inputs are now visible on L5; original0.8B
  page4/append4 passes full-vocab/all42 exact at frontiers3,4,5,9.
  Signed `398e446` adds the matching source-real lifecycle target: prelaunch
  cancel, abandoned Ready, cancel-after-Ready discard, page-boundary commits and
  exact all42 restore to pre-boundary/boundary roots, final shutdown.
  Signed `3041457` corrects restore qualification to fresh root/epoch
  publication at the saved frontier. Cold-paged0.8B lifecycle is accepted by
  retained dotlink job `9feb1394...`: exit0,168.08s,
  `contiguous_warmup=false`, exact cancel/abandon/restore/all42/shutdown.
  Signed `e6aac53` removes the warmup/stage scaffolding and leaves the qualifier
  cold-only. Other intermittent null-exit jobs are signalled-Bubblewrap
  infrastructure events, not ZeroGravity failures. Correction: deployed dotlink
  v0.17.3 does not have main's `SharedProcessExit::Signal`; it records
  `ExitStatus::code()==None` for a signalled child, and its sandbox child is
  Bubblewrap. Timeout/cancel/failure use distinct statuses and Completed disarms
  containment before recording. Controlled inner/sandbox-shell SIGKILL paths
  report numeric137, while failure-time cgroup OOM/pids and restart/poll-failure
  evidence are0. A direct no-inner-supervisor cold run still reproduced null exit.
  **Original2B page4/append4 source-real acceptance is now green.** The repaired
  local native-GPU harness executes inside the existing Bubblewrap namespace.
  Dotlink v0.17.4 forensics correct the earlier interpretation: it logs every
  stop it initiates, and the relevant window shows only the explicit
  `job_cancel`; a silent long sleep survived until cancellation. Thus earlier
  SIGKILL9s are outside dotlink stop paths and do not establish a quiet-job
  watchdog or heartbeat requirement. With the model foreground and a heartbeat
  sidecar used only as harness plumbing,
  differential `38c1f321...` exits0 in703.17s with full-vocab/all42 exact at
  3/4/5/9, and cold lifecycle `744f36fd...` exits0 in438.18s with
  `cold_load=true`, exact cancel/abandon/restore/all42/shutdown.
  **19 Nov true in-flight cancellation gate accepted on original0.8B paged B1.**
  The qualification-only launch cut pauses only after the ordinary CUDA flight has
  actually enqueued work and before Ready. Known cancellation then waits for a
  physical status readback and retires the existing event without initializing
  submitted Writes or creating Ready: root/all42 remain exact, Vector/staging/page
  backing stays held until completion, returns to the exact preflight occupancy,
  replay commits successfully and final shutdown is clean. Dropping the same
  submitted future instead preserves the accepted fail-safe path: root binding is
  unchanged, service fenced, one event pending,396 submitted handles plus source
  completion owners quarantined and no pool reuse. Two externally SIGKILLed runs
  before terminal semantics remain incomplete; retained direct known-completion
  and heartbeat-assisted unknown-completion runs both exit0. Heartbeat is optional
  transport plumbing only. **19 Nov explicit high-level selector accepted without
  changing defaults:** public `QwenCudaStatePolicy::{Contiguous,Paged}` is exposed
  only through `ModelLoadRequest::QwenCudaWithStatePolicy`; that historical fixed
  `QwenCuda` Contiguous default is superseded by the21 Nov generic smart-config layer.
  Paged now admits native rows4/8
  through the same Hybrid owner; zero/out-of-context bounds still fail before
  source IO. Native B2/B4/B8 cohort state transport is implemented by reusing
  `OrdinaryCandidateState` gather/body/scatter per lane under one cohort flight.
  Contiguous B8 keeps its private-KV fast path; paged `KvInPlace` uses existing
  per-lane KV append. Focused policy tests, strict CUDA clippy and CUDA-serving
  composition check pass. The compact original0.8B Contiguous-vs-Paged B2/B4/B8
  prefill/decode/all42 cell is terminal-green: exit0 in306.84s, exact state/output
  and clean shutdown; two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK paged serving is also terminal-green:8 concurrent page-boundary
  requests,2 outputs, native B8 observed for both Contiguous/Paged, exact token IDs,
  clean shutdown in340.78s. **Paged HTTP is now terminal-green** under the explicit
  child-private-net wrapper accepted by `4688cba`: the same8 concurrent page-boundary
  workload observes native B8 for Contiguous/Paged, exact token IDs and clean
  shutdown in358.07s. Strict test-target Clippy passes. Direct shared-net L5 still
  refuses `--require-private-network`; no isolation was weakened. Fresh matched-vLLM
  timing remains open because no local vLLM runtime is present and retained C8 data
  is not this workload. Full-gate composition found and fixed one generic
  `cuda-native` import boundary for shared hybrid inventory; targeted production
  `cuda-native` now checks cleanly. The warmed monolithic rerun was externally
  SIGKILLed later during ordinary-Qwen feature compilation with no diagnostic and
  remains incomplete. Matched-vLLM rerun is blocked by the retained pinned layer
  store no longer exposing the exact image ID to Podman from this connector; exact
  HF source remains intact and no reconstruction was attempted. **Prefix fork/COW
  substrate now passes physically:** fresh session, independent root, no replay,
  paged partial-tail3->4 COW, exact full logits/all42, immutable cached snapshot,
  clean shutdown in179.13s. **Bounded semantic prefix lookup/eviction is now
  implemented** in the shared engine with exact grouped compatibility, exact units,
  greatest-prefix/newest-tie lookup, duplicate refresh, deterministic FIFO eviction
  and explicit entry/weight caps; immutable payloads are `Arc`-shared and lookup
  allocates nothing. Two focused tests, strict engine Clippy and CUDA composition
  pass. **Scoped worker hit/miss is now accepted.** A validated nonzero
  `PrefixSharingScope` travels beside the queued request; ordinary `request_text`
  remains isolated and explicit `request_text_scoped` opts in. Generic worker restore
  verifies its cursor against actual executor frontier and caches only already-
  committed state-only prompt roots. Qwen owns a paged-only model-local bounded cache;
  contiguous state is unaffected. Physical0.8B page4/max_append64 prompt65 produces
  scheduler model-token deltas65 warm /1 same-scope /65 different-scope with exact
  output ID and clean shutdown in172.98s. The first run exposed and fixed retirement
  ordering by clearing cache snapshots before resident shutdown. **Trusted HTTP
  scoped hit/miss is now accepted:** `ServerBuilder::prefix_sharing_scope` supplies
  one fixed optional scope from the embedding application; no request field/header
  can set it, and unaware services reject scoped admission. Physical0.8B
  page4/max_append64 prompt65 over HTTP records scheduler model-token deltas65 warm /
  1 same scope7 /65 second-server scope8, exact output ID and clean shutdown in
 171.97s.7/7 server tests, strict serving Clippy and CUDA-serving composition pass.
  **Bounded live-snapshot eviction/cache invalidation is now accepted:** trusted
  `invalidate_prefix_scope` removes only currently retained entries for one scope and
  returns exact entry/weight totals; it does not cancel already-admitted work. Safe
  stale-scope handling is stop/drain admission, then invalidate; server lifecycle/
  scope switching alone does not purge.
  Qwen cache count=`2*active`, weight=`active*context`. Physical0.8B active1 proves
  FIFO prefix64 oldest miss/newer hit, purge2/128 + invalidated-scope miss, and512-token
  retained-weight pressure where prefix320 hits but prefix256 was evicted; final
  purge2/448, repeated purge0, clean shutdown in179.12s. Actual resident page-pool
  pressure is now qualified too: original0.8B page4/max_append64 cached prefix64 plus
 5952 externally held real pages fills6144/6144; the next tail returns prelaunch
  Capacity with unchanged root and no vector/staging leak, then exact full-logit
  recovery after release with all pages idle at shutdown in168.51s. One startup
  SIGTERM attempt remains incomplete only. Minimal Qwen diagnostics expose current
  prefix-cache occupancy/bounds and paged-pool allocated/idle/occupied/max/page bytes;
  no cumulative hot-path counters. Host/device OOM is not claimed. Physical overlap
  remains behind event/lease and independent-root gates.
  **Fresh overlap review checkpoint:** do not widen worker scheduling yet.
  `PhysicalQueue` is still single-active per physical card, `ResidentSubmission`
  completion is tied to trusted readback/physical retirement, and Qwen CUDA is pinned
  to one logical stream; more runnable work would therefore not establish physical
  overlap. The lower CUDA substrate now has a same-service fresh secondary stream and
  non-clone actor-owned event. Physical L5 proof records primary+secondary events
  before either wait on disjoint8MiB buffers; secondary was still not Ready on first
  query and both readbacks were exact (`P12_CUDA_SECONDARY_STREAM_EVENT_PASS`). This
  is explicitly a prerequisite, not a throughput/TTFT/ITL or prefill/decode overlap
  claim. **Resident event/lease in-flight ownership is now accepted:** one armed
  `ResidentSubmission` and one exact CUDA event stay coupled until explicit resolution.
  Known completion still requires original readback/validation before Ready;
  cancellation retires after event completion with writes uninitialized; unresolved
  drop fences/quarantines and retains the attached completion owner. Physical marker:
  `P12_CUDA_RESIDENT_INFLIGHT_EVENT_PASS ... queue_width_unchanged=true`.
  **Bounded multi-flight substrate is now accepted:** configurable active-ID set in
  `PhysicalQueue`, production registry still width1, and shared first-Submitted/
  last-Ready accounting over one prepaid model envelope. Existing event-ledger access
  admission remains authoritative. Physical bounded2 dual resident flights on distinct
  CUDA streams/outputs retire in reverse order with exact8MiB readbacks and reusable
  service (`P12_CUDA_RESIDENT_DUAL_FLIGHT_PASS`). Real Qwen/source feedback is now in:
  existing public B8 SDK,8 concurrent original0.8B,48+3, one warm then measured wave.
  Exact native B8 passes, but steady contiguous is4888.231ms/4.910 output tok/s and
  paged5080.588ms/4.724 tok/s. Mean first-token commits are4523ms/4567ms respectively,
  so prefill dominates; decode is ~44 tok/s contiguous and ~31-32 tok/s paged. The
  immediate bottleneck is not queue concurrency **or weight streaming**. Revalidation
  proves active8/context512 remains fully resident:18-root total2,076,877,813B plus B8
  runtime reserve still fits the4.5GiB provider envelope. The generic prefill cohort
  shares projections/stateless RMS but serializes the remaining stateful operators by
  lane; decode already has cached GDN batching and one-token B4/B8 attention. The
  stateless QK-RMS/gate/multiply/SiLU prefill lowering is retained: exact warm48+3 B8
  improved4888.231→4696.591ms contiguous (~3.9%) and5080.588→4907.715ms paged (~3.4%)
  versus the retained no-extension baseline. The historical captured engine
  is fixed B4/47 and qualification-only, so it is not a clean serving fallback. Next
  multi-token attention is now a reusable shared primitive and is wired into equal-row
  B4/B8 prefill groups; the warm48+3 wave stayed exact but TTFT was effectively flat
  (4696.591→4701.433ms contiguous;4907.715→5022.809ms paged), so attention is not the
  dominant remaining cost. Shared multi-token GDN prefill is now accepted: generic
  sequence-aware GDN geometry/workspace plus typed private-root import/export drives one
  B4/B8 cohort runtime over packed activations. Exact warm48+3 B8 moved4701.433→1007.301ms
  contiguous and5022.809→1160.106ms paged in the default unoptimized test profile.
  That profile is not a serving-performance baseline. The same commit/existing cell
  rebuilt non-LTO/opt1/codegen64 is183.932ms/130.483 output tok/s contiguous and
  242.488ms/98.974 paged, with exact tokens/native B8. This already clears the retained
  historical eager-vLLM B8 72.20 tok/s short-wave baseline on contiguous. Future perf
  feedback must use a matched optimized host profile. Continuous refill/regroup now has
  real public-SDK feedback too: active8/native8 with4 short +4 long survivors +4 queued
  rows exposed and fixed a reusable band-layout defect. Width8 cohort storage now retains
  exact B4 and B8 GDN ABI descriptors while sharing one max-width physical scratch arena;
  legal B4 fallback no longer binds B8 extents. Warm refill passed with `{4,8}` on every
  survivor/queued row, demonstrating B8→B4→refill→B8 regrouping. Opt1 goodput for68
  generated tokens:178.769 tok/s contiguous,136.488 paged. The first matched paged-gap
  optimization now removes host-zero allocation/H2D from paged KV staging and fresh-page
  initialization by reusing the bounded pinned device-side word-zero primitive. The same
  optimized8x48+3 SDK cell remains exact/native B8 and measures184.409ms/130.145 output
  tok/s contiguous versus205.724ms/116.661 paged, improving paged from the retained
 242.488ms/98.974 without moving contiguous materially; first-token commits are
 133.988/133.531ms. Physical zero work is now counted as dispatches, including Hybrid
  scatter accounting. The next shared transport slice now collapses per-page KV
  gather copies with a fixed15-page-pair/2-destination pinned ABI under the existing
 32-pointer ceiling; larger prefixes chunk through the same runtime-scalar kernel. The
 48-token/page4 workload therefore gathers12 key/value pages together instead of issuing
 24 page-copy launches per KV domain. The same matched cell passes exact/native B8 at
 176.800ms/135.746 tok/s contiguous and182.505ms/131.504 paged, leaving ~3.2%
  matched wall-time overhead. The final paired gather now also zero-fills the inactive
  staging tail when the bounded span permits it, eliminating the remaining two staging
  zero launches for this cell while preserving the explicit fallback for oversized or
  empty-prefix cases. The same matched cell passes at177.467ms/135.236 tok/s contiguous
  and180.520ms/132.949 paged, only ~1.7% overhead. The production refill shape was
  then rerun on unchanged `e72030c`:4 one-token +4 eight-token survivors +4 queued
  eight-token requests,68 generated tokens, matched opt1/codegen64/non-LTO. It passes
  at400.383ms/169.837 output tok/s contiguous and422.572ms/160.919 paged (~5.5%
  wall-time overhead), materially improving the retained old paged136.488 tok/s result.
  A device-scatter append-copy+tail-zero fusion was measured at421.159ms/161.459 paged,
  only ~0.3% faster than accepted source, and was removed rather than retaining another
  kernel path. The temporary refill probe was removed too. Fresh vLLM remains
  unavailable and is now explicitly owner-deferred. The admitted CUDA context ladder has
  now advanced through **4K,8K and16K on both0.8B and2B public SDK serving**:
  context-2 prompt +2 output, exact replay on a new session, exact GPU producer frontiers
  and clean shutdown. The retained qualifier is current-path capability evidence and
  does not substitute for the missing independent all42 populated archive. The first
  0.8B16K attempt was externally SIGKILLed during Rust compilation before test entry;
  clean residue/GPU/kernel checks plus a cached retry pass make that an infrastructure
  event, not a model result.2B16K passes too. The32K slice then invalidated the old
  admission assumption rather than producing a serving pass: the retained qualifier now
  accepts32768;0.8B32K was externally SIGKILLed twice soon after test entry, while2B32K
  public model load succeeded and the real qualifier ran~230s before external SIGKILL.
  Clean residue/GPU/kernel checks followed each termination. The old2B32K refusal came
  from the pre-streaming resident-weight calculation; shared source admission has had
  streamed-weight fallback since `d16f096`. Current32K storage is now closed from
  the loader's exact shared preflight:0.8B Resident total=3,427,684,813B;2B Streamed
  total=1,925,110,221B. The external SIGKILL also reproduces twice during compile-only
  current-source `cargo test --no-run`, before test entry, with no dotlink-cgroup
  OOM/CPU/pids-limit event and idle GPU. Do not force a refusal, add another context
  fixture, or retry-loop32K. Two later direct trace runs on the exact already-built
  optimized0.8B32K public-SDK binary produced one full pass and one external kill:
  run1 completed in185.18s with exact replay, independent sessions, exact producer
  frontiers and clean shutdown; run2 received `SIGKILL from outside` at~80.7s after
  >60s execution. So0.8B32K serving capability is now positively established once, but
  the old external-run reliability issue no longer obscures2B32K. Fresh matched optimized
  contiguous reruns stay alive normally and reproducibly hit the retained SDK's600s
  first-response timeout at~616–617s total, with no SIGKILL. Simple source-placement
  experiments (partial residency, state-path-first pack ordering, larger serial page
  through16MiB) did not materially improve that boundary. The actual fix is explicit
  paged-state admission with physically reachable COW-page pricing: it preserves the same
  four logical lifecycle roots while keeping all2B32K weights resident. Same32K capacity,
  1024-token public A/B is283.22s contiguous-streamed vs28.56s paged-resident (~9.9x),
  and the retained full32766-token paged run passes in224.80s execution/260.34s wall with
  exact replay/frontiers and clean shutdown. Canonical `QwenCuda` now runs Enabled smart
  config and jointly resolves state representation + native cohort width from exact current
  admission: resident weights first, then widest qualified B8/B4 cohort, then Contiguous
  as a tie-break. User values still win per knob under Enabled. The existing active8 SDK
  cell with native width unspecified Auto-selects8 and physically publishes `{8}` for both
  Contiguous and user-Paged halves at135.979/133.004 tok/s. No benchmark result
  from the earlier killed
  short2B B8 attempt is retained; do not return to residual paged micro-tuning.
```
Line 1445
```markdown
- [ ] Run profile-matched batching/paging/prefix-hit/overlap ablations and genuine
  pinned-vLLM comparisons: established short C1/2/4/8 first, then qualified long
  contexts. Record quality/full-state acceptance, true ITL/TTFT tails, committed
  SLO-goodput, offered/rejected/canceled work, fairness, actual dispatch/copy
  counts and physical memory/fragmentation. Preserve old-profile regressions;
  code presence or fewer launches cannot close serving/performance parity.
```
Line 1472
```markdown
- [ ] **P12 ordered SiLU integration:** private CUDA B1/B2/B4/B8 operator
  passes204 physical old-GPU/CPU differential cases,171562710 exact bit
  comparisons and five fresh failure/abandonment processes. All17 intermediate
  checkpoints, status, canaries and original lease/quarantine ownership pass.
  Independent source review and candidate CUDA/Vulkan/default strict checks
  plus two row-partition tests pass. Candidate library, qualifier, server,
  worker and HTTP release artifacts compile; the exact-source diagnostic
  file-transport unit passes. Paused at the owner's request before starting
  the prepared60-case physical matrix. Full-model integration remains unaccepted:
  complete PTX/loaded-code witnesses, model/StateRoot/serving regressions, both
  original release parity routes, isolated full gate and fresh timing/count
  comparisons remain pending. Existing truncated PTX dump filenames overwrite
  specializations; retain that failed evidence and qualify a collision-safe
  diagnostic before claiming complete instruction coverage.
```
Line 1487
```markdown
- [ ] **Stock2B loader and matched benchmark:** genuine pinned stock2B
  V4 plain/observed loader and independent comparison now pass: all335
  stored tensors inventoried, exact15 MTP exclusions and320 backbone roles;
  both complete vocabularies,496640 native BF16 logit words, remain exact.
  Source/runtime and owned process/group/container/EOF cleanup pass; retain
  the original V3 observer refusal. Both model loaders are prerequisites,
  not cross-engine/full42/default-graph or throughput qualification.
  Actual0.8B eager HTTP policy passes for both providers: identical47 prompt
  IDs, original Rust tokenizer, effective greedy/EOS settings, observed
  cgroup12GiB/swap0/CPU4 caps and authenticated GPU process membership.
  Original owned cleanup closes. Podman unresolved HPIDs establish no
  ownership; every sampled GPU PID must match the numeric owned subset.
  Generated IDs differ under the declared activation/cast profiles. Actual
  0.8B full-output quality covers seven prompts; quality equivalence remains
  unqualified. First unprofiled eager/cold-process/solo comparison completes
  all eight ABBA/BAAB samples: four requests/32 raw tokens per provider.
  Median TTFT13.400s native versus1.561s stock; stock is faster here.
  Cold-process means first request after readiness, not storage-cache cold
  or complete startup latency. Both providers are internally stable, but
  cross-engine IDs/text/usage differ. One stock sample coalesces delivery;
  individual-token ITL and source-correct SLO-goodput remain unqualified.
  The2B eager/cold-process/solo run also completes all eight samples:
  four requests/32 tokens per provider, identical raw IDs/output hashes/
  usage/finish on that one prompt. Median TTFT14.540s native versus1.562s
  stock; all samples have individual token delivery, native ITL p95
  0.186–0.199s versus stock0.026–0.030s. Seven-prompt2B quality remains
  unqualified despite five matching full texts; this prompt establishes no
  numerical equivalence. Finish default-route, warm/concurrent workloads
  and physical counts;
  this bounded observation does not establish numerical or serving parity.
```
Line 1518
```markdown
- [ ] **Production CUDA graph admission:** signed `5bf440d` first made the
  graph identity/pin/replay/owner substrate available to production `cuda-native`
  without selecting it. Signed `db7be60` now adds explicit opaque graph-resource
  admission through the **same** resident ledger/provider envelope used by managed
  buffers and other foreign driver resources; no second ResourceArbiter domain was
  added. The policy reserve is deliberately labeled policy, not measured CUDA
  internals:64KiB control + one4KiB page per prepaid source-dispatch slot + Rust
  graph/receipt/lease-access-vector metadata. It is reserved before `graph_prepare`,
  can grow only before capture starts, must cover the captured dispatch count,
  travels with CaptureWindow/CapturedResidentGraph/quarantine owners, and releases
  only after the existing trusted retirement path. Capture and retirement queue
  work declare that already-prepaid footprint as `AllocationClass::Other`; the
  physical queue remains scheduling-only and never charges the global envelope
  twice. Actual CUDA driver graph bytes/node enumeration remain **unqualified**.
```
Line 1562
```markdown
- [~] One later repeat observed a transient post-capture total resident-byte
  mismatch of exactly15,339,840 bytes with pending_events=0 and an empty physical
  queue. The run failed closed before replay. The condition did **not** reproduce
  in four consecutive subsequent physical runs; all four returned41MiB and the
  final strengthened run explicitly proved charge-retained-while-live=true and
  charge-released-on-retire=true. Do not weaken the idle invariant. If it recurs,
  the `81b7c71` witness reports warm/steady foreign bytes, graph resource bytes,
  charge count and Arc strong counts so the actual ownership boundary can be
  localized. CUDA driver-internal graph bytes/node enumeration remain unqualified.
  This is correctness/lifetime qualification only, not graph performance or
  production serving selection.
```
Line 1633
```markdown
- [ ] **P12 fused continuous GPU serving:** extend the accepted CUDA B2/B4/B8
  HTTP path with paged hybrid KV/recurrent cache, physically safe
  prefill/decode overlap and fairness. Unequal decode frontiers and
  compatible refill are accepted within the B7 source/context scope.
  Extend full-logit/StateRoot qualification to other advertised trained
  profiles/backends and full GPU prefill. Measure actual p50/p95 TTFT,
  true token ITL, committed SLO-goodput, fairness, memory and physical
  dispatch counts against genuine pinned vLLM V1 with equivalent
  source/quant/tokenizer/hardware, cold/warm conditions and caps.
  Local release smoke and fewer launches do not qualify performance.
  Separate native0.8B B2 CUPTI diagnostic records64328 actual kernels and
  64328 successful direct launch calls, zero dropped records and exact source
  counter delta; plain/observed complete outputs and owned retirement match.
  A fresh accepted-baseline0.8B canonical C1 diagnostic also validates all
  four native/stock plain/observed processes:236270 actual native kernels
  and direct launches equal the source delta, zero dropped records/errors;
  exact provider-internal outputs and original owned retirement pass.
  Stock public profiler records9318 kernel activities/8810 host launches,
  but its losslessness/all-process coverage remains unverified. Independent
  validators and ROOT/peer metadata reviews pass. These observations qualify
  the native windows only; complete matched hardware counts, profiler device
  allocation admission, source-correct goodput and profiled timing remain
  unqualified. Equivalent default-route/warm/concurrent vLLM timing stays open.
```
Line 1657
```markdown
- [ ] Connect accepted core `ContextOwner`/`ContextReader` snapshot
  capability to the real router's authenticated session/turn frontier:
  source-scoped application/shared grants, per-application and per-tenant
  ownership, immutable complete context records, explicit ON/OFF context
  selection, short-lock optimistic source epochs and cancel/revoke
  invalidation. Recheck `require_fresh` at TaskCoordinator delivery and
  bind source/graph generations to model/media StateRoot publication.
  DecisionAdapter is a typed callback boundary, not trained NanoJev
  logits or actual ASR context support. Cross-session/host source sync,
  bounded CPU staging and QoS, media quality A/B and revocation/stream
  cancellation remain open.
```
Line 1669
```markdown
- [ ] One router must snapshot each enabled, source-granted context
  stream at the declared turn/graph epoch before live ASR. Default only
  committed user/assistant session content; explicitly selected tool
  call/result, application-owned system/developer prompts and authorized
  shared/cross-user records are eligible. Strict source ownership and
  requested grants, not a blanket category blacklist, govern access.
  No same-turn LLM feedback loop or unauthorized sources/tenants, raw
  unowned KV pointers or tool-secret leaks. The ON/OFF toggle leaves
  typed graph topology stable; OFF performs no retrieval. Bound
  configurable 4KiB..1MiB plus physical admission, ordered filters,
  typed decision models, credit/backpressure, stale ACKs and source-real
  accuracy/consent tests before live mode.
```
Line 1682
```markdown
- [ ] Make YAML/repeatable-flag compiled pipeline configs a first-class
  source-bound router input: many model IDs, many typed component DAGs,
  many explicit protocol/route bindings within ONE process; one model
  can serve standalone chat and ASR→diarization→LLM→TTS. Preserve
  direct one-model CLI execution with no config requirement. Current
  pipeline check is pure scaffolding; implement model residency,
  admission, TaskCoordinator execution, generation/hot reload and
  authenticated OpenAI/SSE/WebSocket/WebRTC transport, then enable
  pipeline run/serve only after source/physical tests.
```
Line 1691
```markdown
- [ ] Distinguish model-trained MTP weights and Qwen Flash-Next
  learned n-gram embedding bank from runtime n-gram/suffix
  speculative decoding (no extra source required). Verify
  accept/reject and complete rollback/grammar RNG across
  QSA/GDN/MoE before any speed claim.
```
Line 1697
```markdown
- [ ] Implement canonical TaskRequest/coordinator workers and CLI/SDK/API integration, model routing/residency lifecycle, explicit supported OpenAI/Anthropic interfaces, streaming/tools/reasoning/schema/sampling and truthful capabilities.
```
Line 1698
```markdown
- [ ] Enforce separate API/tenant payload, queued-prefill/residency and physical active-step admission; bounded overload, cancellation, disconnect, stale epochs and output backpressure.
```
Line 1699
```markdown
- [ ] Add real compatible continuous/grouped batches, aged chunked prefill, decode/media fairness and finite joint batch/draft/expert/kernel/placement plans; no per-token catalog/JSON/global-lock work.
```
Line 1700
```markdown
- [ ] Finish Qwen basics before optimizations; enumerate the complete pinned llama.cpp/vLLM union, public and internal surfaces. Preserve 105 provisional groups/145 document seeds and CLI/API frontiers as unreviewed inputs, not exhaustive parity.
```
Line 1701
```markdown
- [ ] Implement every applicable sampler/logits-processor/RNG/logprob/grammar/tool/stop/reasoning composition and its independently verified outputs.
```
Line 1702
```markdown
- [ ] Qualify target-authoritative MTP, draft model, n-gram/suffix, EAGLE, DFlash/DFlash2, DSpark and related registered strategies; DSpark2 exact primary source/version remains unresolved.
```
Line 1703
```markdown
- [ ] Test all accepted-prefix lengths, target-distribution correction, target/draft RNG/grammar ownership, full KV/recurrent/index/media rollback, physical branch admission and authentic cancellation/quarantine.
```
Line 1704
```markdown
- [ ] Jointly benchmark material combinations, adaptive depth/backoff and all offered/rejected/canceled work: committed SLO-goodput, TTFT/ITL tails, fairness, memory and energy versus equivalent pinned vLLM/V1/Omni.
```
Line 1705
```markdown
- [ ] Preserve zero untriaged frontier/disposition requirements before any full-parity claim; synthetic acceptance, fewer launches and competitor measurements do not establish local parity or speed.
```

## Appendix D — interrupted/recovered UX-11D working-set observation

Captured at 2026-11-28T02:42:02.703782+00:00 (L5 clock). This is a read-only recovery aid; source may have advanced. Do not apply the patch wholesale or consider observed staged bytes accepted. The generated Web asset is included in the signed D commit; regenerate from actual source when needed rather than duplicate minified bytes. Do not copy unrelated user/parallel plan content into the D patch.

```text
HEAD ac35fb14b8dcc059deeede24cecba8712decf9da
origin/main 3156ce45750e838c7ace72dc7d8c0c06aa762c3b
## main...origin/main [ahead 36]
 M .agents/plans/TODO.md
 M Cargo.toml
?? .agents/plans/programmable-service/

Index:

Unstaged:
 .agents/plans/TODO.md | 1 +
 Cargo.toml            | 8 ++++++++
 2 files changed, 9 insertions(+)

Worktrees:
/home/pvl/spaces/abird/src/zerogravity ac35fb14 [main]
```

### Initial interruption and final reconciliation

At initial inspection HEAD was d2a96f45 and index contained the original
38-line addition of nix/gpu-runtime.nix. The worktree had the subsequent
unstaged corrections to that file and the D source modifications listed
below (the D documentation was being written concurrently). The separate
Cargo.toml, shared plan queue and untracked programmable-service work were
not D changes. The recovering owner landed the following exact signed
24-path implementation/documentation set at ac35fb14 during this handoff.
The final index was empty; no remaining dirty D source observed. Keep the
user's unrelated work and these two new handoff docs intact.

```text
M	.agents/docs/CURRENT_HANDOFF.md
M	.agents/plans/README.md
M	.agents/plans/cli-device-routing/TODO.md
M	.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md
M	crates/zerogravity-artifacts/src/cache/manifest.rs
M	crates/zerogravity-artifacts/src/cache/mod.rs
M	crates/zerogravity-cli/src/resident.rs
M	crates/zerogravity-cli/src/run_cli/qwen_source.rs
M	crates/zerogravity-cli/src/run_cli/source.rs
M	crates/zerogravity-cli/src/tui.rs
M	crates/zerogravity-cli/src/tui/controls.rs
M	crates/zerogravity-cli/src/tui/library.rs
M	crates/zerogravity-cli/src/web/wire.rs
M	crates/zerogravity-cli/tests/run_unified.rs
M	crates/zerogravity-cli/web/dist/app.js
M	crates/zerogravity-cli/web/src/library.jsx
M	crates/zerogravity/src/control/cache.rs
M	crates/zerogravity/src/prepare/source.rs
M	docs/CLI.md
M	flake.nix
M	nix/default.nix
M	nix/dev.nix
A	nix/gpu-runtime.nix
M	nix/native.nix
```

Recover exact source bytes from current Git, not interim staged bytes:

```bash
git show ac35fb14b8dcc059deeede24cecba8712decf9da
git diff d2a96f457a266fd54d7bf474dfb089859871493c ac35fb14b8dcc059deeede24cecba8712decf9da
```

No original source delta is lost: the whole D change is committed. The
complete committed engineering-document delta is in Appendix B. Earlier
partial source was inspected only to reconcile ownership and diagnosis.

### Executed evidence locations

See §6/§7 for scope and outcome. Run-local target logs and scripts are not tracked; do not promote them to canonical fixtures or assume they are retained forever. At observation:

```text
target/ux11d-agent-actual.log (file)
target/ux11d-agent-cuda129-check.log (file)
target/ux11d-agent-full (file)
target/ux11d-agent-validation (directory)
target/ux11d-agent-validation.py (file)
target/ux11d-check.log (file)
target/ux11d-final-gate.log (file)
target/ux11d-focused-retry.log (file)
target/ux11d-focused.log (file)
target/ux11d-frontend-process.log (file)
target/ux11d-l5-launch.sh (file)
target/ux11d-l5-repro (directory)
target/ux11d-l5-repro.log (file)
target/ux11d-l5-repro.py (file)
target/ux11d-launcher-devices.json (file)
target/ux11d-lint-retry.log (file)
target/ux11d-native-executable (file)
target/ux11d-nix-before.log (file)
target/ux11d-nix-build.log (file)
target/ux11d-nix-dry-run.log (file)
target/ux11d-nix-full-eval.log (file)
target/ux11d-nixpkgs-path (file)
target/ux11d-package-contract.json (file)
target/ux11d-package-contract.stderr (file)
target/ux11d-package-contract2.json (file)
target/ux11d-package-contract2.stderr (file)
target/ux11d-pinned-cuda-check.log (file)
target/ux11d-pty-appearance.log (file)
target/ux11d-pty-controls.log (file)
target/ux11d-pty-editor.log (file)
target/ux11d-pty-ergonomics.log (file)
target/ux11d-pty-mouse.log (file)
target/ux11d-pty-shell.log (file)
target/ux11d-recovered-gate.log (file)
target/ux11d-recovery-check.log (file)
target/ux11d-runtime-eval.json (file)
target/ux11d-runtime-eval2.json (file)
target/ux11d-runtime-evaluated.json (file)
target/ux11d-runtime-paths.json (file)
target/ux11d-shell-hook.sh (file)
```

End of handoff. The companion prompt and live owning documents govern recovery. No implementation/staging/commit/push performed by this documentation turn.
