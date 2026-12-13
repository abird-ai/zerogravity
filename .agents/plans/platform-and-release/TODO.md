# Platform and release

**Current authority:** [plan queue](../TODO.md) and [implementation plan](../FULL_IMPLEMENTATION_PLAN.md)
set delivery order. Dated priority, continuation and status statements below
are historical evidence unless confirmed by the current selected scope; keep
all unfinished requirements and actual qualification limits.

Provenance commit: `6d74f76`.
Scope: remaining P00/P04/P05/P08/P20/P21/P22/P23.
Contracts: [P00–P23 roadmap](../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-plans-implementation-roadmap-md),
[minimal execution spine](../../docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
[compiler/task refinement](../../docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md),
[release gates](../RELEASE_ACCEPTANCE_GATES.md).

## Uncommitted

- [ ] Public Windows one-liner end to end on Windows. Public lookup and
  checksum passed on Linux; Windows CI installed from local HTTP.
  Keep versioned tags, license review, signing policy and platform
  signing/notarization separate. No stable release requested.

Desktop `product` binaries and installers passed on all four native runners
([hosted qualification](#f6e7b1a0--qualify-the-windows-product-on-native-ntfs)).
Windows local HF import, by-name aliases/exchange and reclamation remain
unsupported. ARM64 Windows excludes HIP. Maintain these builds, dependency
boundaries, installers and basic native behavior. Defer new desktop features and
physical GPU parity; they do not gate [Linux x86-64 backend delivery](../FULL_IMPLEMENTATION_PLAN.md#delivery-order).

User-priority release parity (2 Dec): use one product feature profile,
independent of model and backend selection. Deliver in coherent batches:
- [x] Enable full existing CPU product on both static musl architectures
  (shared CLI `product` feature, independent model/backend selection).
  Actual optimized x86-64/ARM64 binaries built; static linkage and checksums
  verified. Cold startup, cache listing, acquisition preview, daemon
  lifecycle and MCP stdio passed on both (ARM64 QEMU); x86-64 authorized
  local GGUF generation and HTTP inference with joined retirement passed.
  Original Qwen Safetensors CPU route remains unsupported. No model fetch.
  Gemma 4 remains last.
- [x] Port the supported desktop cache, cold host admission, process signals and
  authenticated native transport through shared platform primitives; enable the
  common product profile. Keep handle-relative access, no-replace/exchange
  where supported, private peer authorization and joined shutdown. Historical
  implementation checkpoints below precede hosted qualification.
  Shared artifact cache/acquisition, facade and CLI now compile on Intel
  and ARM64 macOS. Release profiles select acquisition. Darwin uses the
  existing POSIX owner with exact directory-entry spelling checks on local
  APFS (both case modes), preserves Unicode bytes, refuses lookup aliases
  for existing entries/mutations, and retains enforced ownership/no extended
  ACL admission. Same-volume local import only. Linux uses direct rustix;
  inventory walks retain native enumeration and binding checks.
  Existing Linux artifact/CLI regressions, strict Clippy and default full
  CLI check passed. Both Mac CPU/product checks and artifact unit-test
  linking passed; the release validator now exercises exact-name local
  publication and alias refusal on the actual GNU/musl/Mac binaries.
  Recovered 7318982e without source changes on 3 Dec: isolated source,
  cache and acquisition phases (including strict Clippy) and full default
  CLI check passed. Both optimized Mac distributions and refreshed x86-64
  static musl realized; all three headers/checksums verified, actual
  static musl cache smoke passed. Native Mac filesystem execution remains
  open until the existing GitHub native-runner gate runs. See the
  [desktop portability handoff](../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-full-comprehensive-handoff-2026-12-03-desktop-portability-and-release-md).
  Implemented shared foreground cancellation and native desktop cold memory
  observations; enabled serving in desktop release profiles. Linux existing
  CLI/process/serving shutdown and host-memory regressions plus strict Clippy
  passed; core compiles on all four desktop targets. Both optimized macOS
  artifacts built and checksums passed. Windows x86-64 CPU-serving check
  passed; full Windows distributions interrupted by turn deadline. Ad hoc
  Windows debug link lacked the MinGW pthread archive in its search path.
  Finish standard Windows builds and native serving/lifecycle validation;
  cache publication and authenticated local transport remain open. Windows
  job ancestry and finite macOS process limits fail closed as unknown.
  3 Dec continuation: macOS native attachment, process hosting, MCP and
  attached TUI/Web now share the existing POSIX Service/Client protocol
  and lifetime lock. Cache and endpoint traversal share the optional
  core Darwin exact-name and descriptor ACL checks; the engine retains
  its original dependency boundary. Socket operations use a short-lived
  joined thread with a directory-descriptor-relative cwd and nonblocking
  connect, preserving the process cwd, peer UID verification and original
  endpoint identity/retirement checks. Long absolute paths are supported
  subject to the Darwin socket leaf limit. Missing XDG_RUNTIME_DIR selects
  the OS-private per-user cache base on Darwin; unsafe explicit overrides
  refuse. Both Mac release definitions select the common product profile.
  The POSIX release gate now exercises actual daemon/MCP identity,
  duplicate-owner refusal, case aliases where present, and joined signals.
  Final cross checks on both Darwin architectures passed for CPU/Qwen,
  Vulkan and the complete product, including native/control/process test
  targets. Isolated Linux source/architecture checks, default production
  CLI compilation, two GPU runtime-discovery tests, acquisition/native
  strict Clippy and native-only control/native/process tests (18/0/0)
  passed. The richer acquisition/native/MCP-HTTP facade strict Clippy
  and its control, MCP, MCP-HTTP, native and process tests also passed
  (36/0/0). Remaining CLI-native/MCP and UI gate checks stopped before
  completion at the turn limit. Both optimized Mac dependency closures
  realized, but the Nix build timed out during final product compilation;
  neither new distribution is realized. Resume those standard builds
  using the cached closures. The new release smoke passed on the accepted x86-64 static
  musl binary without source changes to that binary. Logs are under
  target/desktop-native-{assembled,focused,mac-final-check,
  mac-intel-final-check,mac-release,smoke}.log. The complete assembled
  gate was interrupted during GPU checks to prioritize the changed
  native routes within the turn limit; do not infer full acceptance.
  Native Mac execution (including ACLs, runtime-directory discovery,
  cancellation and APFS semantics) is still unqualified; Windows cache,
  transport/MCP hosting and full product releases remain the next scope.
  3 Dec continuation: both optimized Mac product distributions from
  f73afd0c realized; SHA256 and Mach-O architecture/header checks passed.
  Windows canonical artifact cache and acquisition now share the original
  transaction, quota, snapshot, ref, partial and provider owners through
  static platform operations. Core Windows filesystem primitives use
  relative NT handles, exact-name/identity checks, private owner SID/DACL,
  local NTFS admission, byte-range locks, independent reader handles and
  native namespace mutations. Existing POSIX behavior retained. No new
  dependency versions. Final x86-64 GNU and ARM64 gnullvm cache/acquisition
  diagnostic library and cache_windows test cross-checks passed; x86-64
  canonical fixture linked before final FFI safety refinements. Linux
  source/cache/acquisition validation phases passed. Wine rejected the
  emulated filesystem at local-disk admission; neither Windows behavioral
  fixture passed there. Do not relax local NTFS or security requirements.
  Native Windows qualification remains required: run the reused canonical
  publication/ref/retained-lease test and exact-name/private-root fixture
  via cargo test --locked -p zerogravity-artifacts --no-default-features
  --features cache --test cache_windows on actual local NTFS.
  Windows by-name exchange, local HF reparse import, reclamation and
  source/model bridge remain gated; facade/CLI release enablement and
  native pipe attachment/MCP hosting are pending. No native runtime or
  full desktop parity claim. Resume native qualification and integration
  before enabling the common product profile. Full assembled gate remains
  open; no model, benchmark or GPU launch in this continuation.
  Windows canonical cache publication is now wired through the SDK, CLI
  and verified source bridge (see Windows cache integration below).
  Windows source builds now have authenticated local SDK attachment and a
  foreground daemon. MCP stdio and attached TUI/Web now share the desktop
  process host (below). Next: native Windows and Mac runner execution. Keep
  the common Windows release profile gated on these routes. Windows local
  HF import, by-name exchange and reclamation are still unsupported. All
  Linux workspace phases for the desktop batch passed across the interrupted
  run and its six-phase continuation; native Windows/macOS gates remain open.
- [x] Separate optional CUDA attention provider compilation, runtime
  availability and selection. Default CUDA distributions should support
  FlashAttention/FlashInfer without mandatory CUDA/C++ startup linkage;
  load compatible precompiled providers at cold preparation, price only
  selected scratch, retain the built-in provider, and refuse unsupported
  device/shape/ABI contracts before submission. Keep physical and numerical
  acceptance separate from compiled availability.
  GNU CUDA now includes both loaders without linking either kernel or a
  CUDA/C++ runtime at startup. Host-selected absolute paths, versioned ABI,
  original-queue probes, phase scratch and completion ownership are separate
  from eligibility. On L5 SM86 the FA2 bridge matched 96,256/96,256 retained
  BF16 prefill words, but missed an unmasked `-Inf` score with finite output
  and LSE (builtin status `0x2`). FlashInfer cached decode differed on
  283/2,048 words, max absolute error 0.0078125. The exact reference profile
  therefore refuses explicit requests for either; both actual CLI requests
  refused. The ordinary Qwen3.5-0.8B CUDA run (47 prompt, 3 generated) with
  unset paths used builtin and matched the pre-hold FA2 trial’s output. This
  is not a throughput comparison. Keep the standalone arithmetic and typed
  queue adapters. Loader and product integration landed in `9c887ad0`.
  All isolated workspace phases passed. The attached cache/checkpoint PTY
  fixtures now wait for actual modal dismissal, not a visible page behind it.
  The PTY driver defers cancellation until it owns the child and finishes
  reaping it. Interruption during spawn, assertion cleanup and repeated TERM
  no longer leaves a detached TUI; the original assertion remains visible.
- [x] FA2 v2: flag nonfinite raw QK on the original status word before
  masking, only for real, causally visible positions. Preserve prior bits;
  no second QK pass, status allocation or graph capture. Round the carried
  FP32 softmax denominator before adding the next tile’s probabilities.
  On L5 SM86, the latter fixed 16/36,864 wrong finite BF16 output words
  (absolute query 96) on identical operands. The final DSO matched builtin
  on 581,632/581,632 BF16 words across 12 cases, including the authenticated
  96,256-word prefill. Visible overflow set `0x2` despite finite output/LSE;
  future and padded positions preserved status. Raw DSO status is for scores,
  not output: active NaN V and finite PV overflow produced nonfinite output
  without a raw fault. The real resident `enqueue_fa2` and its output check
  flagged both on the original status word; the same charged queue passed
  the visible/masked and row-96 arithmetic controls and joined retirement.
  Source/architecture, cold-plan pricing/refusal and CPU passed. The
  disk-limited workspace gate resumed at `sdk` and passed through `tooling`;
  final source and GPU phases passed on the production v3 changes.
- [x] Preserve a NaN softmax denominator; only zero selects inverse one.
  Finite Q/K and zero V at rows 64, base 64, capacity 512 produced 14,336
  false zeros in FA2. The corrected DSO matched all 131,072 builtin words,
  including NaNs in the final seven rows. The real resident enqueue plus
  output certificate preserved the seeded status and raised `0x2`; LSE is
  not a fault proxy.
- [x] Original Qwen3.5-0.8B SM86 comparison: configured FA2 v2 through the
  qualification entry point only. On an idle L5 RTX 3060 the corrected DSO
  (`4f44a7b4…19dfd`) executed one cold probe and six prefill enqueues on the
  original actor/stream (47 rows, base 0, capacity 512, 8 Q / 2 KV heads).
  Full logits and all 42 committed state domains matched the authenticated
  reference exactly at frontiers 47–50, with actual autoregressive feedback
  and builtin decode. Shutdown joined; the GPU was idle again afterward.
- [x] Use the ordinary cold selector for explicit FA2 prefill on the SM86
  reference route; remove the qualification-only loader. Rebuild providers
  for v3 so earlier incompatible v2 libraries fail before launch. All four
  kernel machine-code sections and embedded PTX entries matched the qualified
  corrected v2 build. The optimized CLI refused v2 and ran v3: one
  original-queue probe, six actual 47-row prefill calls, three output tokens.
  Unset, decode and cohort paths remain built-in.
  Matched original Qwen3.5-0.8B HTTP servers (C1, context 512, same PCI GPU
  and memory caps) returned identical 47+3 and 94+3 IDs/usage, no prefix
  hits, and joined shutdown. In two opposite-order pairs (7 warmed requests
  per arm), median time to first token in ms, built-in/FA2: 40.4/38.0,
  then 52.5/54.2. No consistent latency win or matched vLLM run.
- [x] Prepare FlashInfer SIMT partition occupancy once on the original queue;
  v2 reports nonfinite visible raw scores into the carried status word.
  The output certificate still checks the final BF16 result. On SM86 v2
  matched stock v1 on 13,824/13,824 words, including GQA 3 and a partitioned
  one-chunk merge. A key-256 overflow set `0x2` at length 257, not at 256,
  although outputs stayed finite. The real resident route also detected a
  NaN V on the last partial partition and retired on its charged queue.
  Run physical diagnostics in separate processes: the compiler reservation
  is process-lifetime, not released by model shutdown.
- [x] Qualify explicit FlashInfer MMA v3 single-request decode on Linux SM86.
  Stock SIMT differed on 283/2,048 authenticated BF16 words; rounding its PV
  weights still differed on 250. Keep v2 separate; never select it for the
  reference profile. V3 specializes FlashInfer's single-query prefill MMA
  (GQA 4, head 256, four Q warps / one KV warp, 96 KiB shared, no global
  scratch). Descending 64-key tiles, FP32 lane sums with rounded carry,
  BF16 PV and final XOR 2 then 1 matched all 38,912 builtin words in 19
  SM86 cases, including the original capture, row-96 midpoint and NaNs.
  On original Qwen3.5-0.8B with builtin prefill, the debugger observed one
  cold probe and 18 v3 launches on the original actor/stream: six at each
  KV length 48, 49 and 50. All 248,320 logits and all 42 committed state
  domains matched the authenticated reference at each frontier 47–50 with
  actual autoregressive feedback. Joined retirement; no default or cohort
  change. Separate resident processes passed v3 score, zero/NaN denominator,
  NaN V, finite PV overflow and midpoint checks, v2 partition faults and FA2
  status. Ordinary `run` refused the v2-only DSO (exit 2); with v3 it made
  one probe and 12 enqueues on the original driver stream for 47+3 tokens.
  Counterbalanced HTTP `serve` (C1, 47+16, 12 warmed requests/arm) kept
  IDs, text and usage equal and all four workers joined. Median client
  inter-token latency, builtin/v3: AB 19.62/21.52 ms, BA 20.20/22.55 ms;
  pooled 360 intervals/provider 19.86/22.15 ms. Pooled TTFT 44.25/41.58 ms
  with builtin prefill in both. V3 was slower on decode here: explicit
  opt-in only, no automatic selection, kernel-time or vLLM comparison.
  Strict optional-provider Clippy and all 13 isolated workspace phases passed.
- [x] Add distinct dynamic musl CPU/Vulkan product distributions on x86-64
  and ARM64. GNU remains the installer default; `musl` stays static CPU-only;
  explicit `musl-vulkan` never falls back. Use the original authenticated
  client for a compatible GNU host; no per-operator IPC or mixed libc.
- [x] Qualify actual Vulkan model output with the x86-64 musl distribution
  on X2 (below). Native ARM64 Alpine CI passed with software Vulkan; ARM64
  hardware model execution remains open.
- [ ] Keep Windows ARM64 CPU/CUDA/Vulkan only (explicit user instruction:
  no HIP/ROCm). Windows x86-64 retains HIP. Metal remains a later separate
  backend. Include Gemma 4 consistently and complete its production routes
  last, after the preceding portability/provider work.

- [ ] Owner23Oct: bring Vulkan execution to CUDA feature/correctness parity;
  use ROCm/HIP for AMD including pvl-x2 gfx1151. Vulkan source catalogue
  landed in `19ff059`; the real offline build PASSED on x2 25Oct (v-build,
  1,006.6s, three artifacts) and v-admin/v-bootstrap closures are green;
  V cases are blocked on the v-resident validator/producer field fix
  (PM handoff §2.3) — no Vulkan parity or performance claim yet. Reuse existing physical
  identity/arbiter/service/queue/quarantine. Separate compiled, available and
  qualified source/layout/math capabilities; refuse before allocation/launch
  when unsupported. Preserve gfx90c launch hold and source/SDK acquisition rules.
- [ ] Apply the owner-approved [static-native reuse/direct-port rule](../pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md#reuse-first-across-all-implementations-and-harnesses)
  to all implementations and correctness tooling: exact MIT/Apache file and
  transitive license/NOTICE review, suitable Rust/static C ABI library first,
  otherwise faithful smallest-component port with attribution and fixtures.
- [ ] Prove actual final binary linkage for selected reused components across
  supported targets: native toolchain and ABI/error/thread/allocator boundaries,
  no accidental Python/PyTorch/foreign-server runtime, declared optional device
  interfaces, native fixture/diagnostic support and feature-isolated packaging.
  Statically linked components do not alone prove the entire binary is static.
- [ ] Verify shared effective-configuration explanation/revision handling and
  replacement compatibility across allocator/provider implementations; preserve
  original resource/session/completion authorities and old-reader retirement.
- [ ] Generalize the working typed forward plan into verified effectful semantic regions/task control, closed provider substitution, bounded shape/kernel caches and explicit command/resource legality; no new persistent IR/runtime without a real need.
- [ ] Prove artifact→model→compiled task→coordinator→output and explain-plan for supported tasks, including source-qualified preselected fallback and no selected-GPU-error CPU substitution.
- [ ] Run extension drills for one stateful semantic op, device/provider, non-token TaskProgram, quant/storage/API adapter and optional ParameterVersion/TrainStep seam; future training is not thereby implemented.
- [ ] Finish per-file source/model/license/NOTICE/SBOM policy, malformed-input fuzzing and ownership/security review, authenticated APIs/private caches and qualified driver/device safety.
- [ ] Verify Nix/module/native/cross packages and installer/release behavior on actual Linux/Windows/macOS target access; packaging definitions alone do not prove platform support.
  UX-11D native package realized and physically qualified on L5
  at 3ec574ab (CUDA12.9/ROCm7.2.3). Normal trusted Nix realization
  fetched the declared closure; no lock changes. 28573dc0 preserves
  real registry path patches in shared Crane dependency builds;
  3ec574ab preserves complete declared package source trees. Exact
  source integrity, native release, clean wrapper startup, discovery,
  Auto CUDA original 0.8B generation, precise HIP capacity and source
  refusals, joined retirement passed. The native runtime-discovery work
  subsequently passed CUDA and ROCm physical smoke tests and raw Cargo
  CUDA autodiscovery; the assembled workspace gate passed. The full
  x86-64 GNU release built in isolated Debian 12 (glibc 2.36) with
  Rust 1.95.0; ELF ABI, SDK-free startup and installer checks passed
  (observed GLIBC_2.35, no mandatory GPU libraries or build-local RPATH).
  The eight-asset release workflow now builds on main/PR/manual/tag runs
  and requires matching native startup checks before publishing. All six
  original CPU cross artifacts realized and passed their checksums. Expanded
  target feature policy: both GNU Linux architectures select all production
  features; Windows x86-64 selects CUDA/HIP/Vulkan, Windows ARM64 selects
  CUDA/Vulkan (no vendor ARM64 Windows HIP SDK), both macOS architectures
  select Vulkan portability. Static musl remains CPU-only. Cross builds exposed
  missing Windows resource-compiler aliases, Linux-only source-resident
  module imports on Windows and an unnecessary macOS build-time Vulkan SDK
  requirement; the fixes preserve the Linux source routes. GNU x86-64 and
  musl x86-64 startup contracts, formatting and workflow lint passed.
  GPU-enabled Windows and macOS cross builds succeeded on both architectures,
  with correct executable formats/checksums and no mandatory vendor GPU
  imports. Windows needed a Linux-only captured-route guard; ARM64 GNU
  compilation exposed and resolved C-char signedness assumptions in CUDA/HIP.
  Full-feature GNU compilation checks passed on x86-64 and ARM64.
  Optimized ARM64 GNU cross-link against the Bookworm sysroot passed
  the glibc baseline (observed GLIBC_2.34), standard interpreter, dynamic
  imports and SDK-free startup in the isolated Debian root under QEMU.
  ARM64 musl and Windows x86-64 (Wine) emulated startup also passed.
  The common startup validator checks executable headers as well as runner
  architecture. CI builds each cross target on its own runner, reusing
  existing dist outputs and metadata shared with release-all to bound
  hosted-runner disk/memory. The final six-target Nix aggregate and both
  optimized GNU artifacts realized with the same Rust source; all eight
  executable headers, checksums and version/platform metadata passed.
  Refreshed x86-64 GNU startup/installer, both musl startup checks
  (ARM64 via QEMU), and Windows x86-64 Wine startup passed. Publication
  assembly exercised locally with a stub publisher, including missing-asset
  and wrong-tag refusals. Native GitHub runner validation remains open;
  direct Metal, non-Linux source-exact GPU routes and
  physical execution qualification are separate work. See DEVELOPMENT.md. Ordinary declared build dependency
  fetching is authorized under AGENTS.md; do not disable substitution
  or require new approval for cache misses. Keep locked/offline
  compilation, not unnecessarily offline Nix acquisition.
- [ ] Maintain minimal/default/composed CPU-free feature isolation, one lock/version authority and truthful unsupported capability behavior.
- [ ] Gate bounded compiler/autotune/AOT caches by source/device/driver/shape and retain negative candidates; no unbounded first-request search.
- [ ] Complete reproducible/signing/release policy and fair model/task/quality/performance matrices with cold/warm, p50/p95/p99, memory/energy and uncertainty. Push/tag/release remain separately authorized actions.
- [ ] Demonstrate compatibility/invalidation of operator/task/state/plan caches and bounded change radius before broader platform claims.

- [ ] Before a true zero-copy strided View is enabled, validate contiguity against stored value provenance and test public PlanValue retargeting. Current View physically materializes dense output; retain cached-element and dynamic range guards.
- [ ] Preserve one GPU-library service/queue/quarantine owner and cold generic-plan admission through packaging changes; verify actual final downstream links, not only compiler/type checks.

## Committed

### f6e7b1a0 — qualify the Windows product on native NTFS

- [x] [Run 47483753577](https://github.com/abird-ai/zerogravity/actions/runs/47483753577):
  23 jobs passed, none failed. Only tag publication was skipped. Both Windows
  source jobs passed the editor transaction and exact-name/identity cleanup.
  The downloaded [x64](https://github.com/abird-ai/zerogravity/actions/runs/47483753577/job/145573036622)
  and [ARM64](https://github.com/abird-ai/zerogravity/actions/runs/47483753577/job/145573036528)
  executables each passed checksum, architecture, cold startup, all 14 packaged
  CLI cases on local NTFS, and actual PowerShell installation. Linux GNU/musl,
  both Macs and workspace quality passed. No release was published.
- [Previous run](https://github.com/abird-ai/zerogravity/actions/runs/47356535243):
  ARM64 passed; x64 failed the editor rename in both jobs and skipped installation.
- On Server 2022 WinPE x64 (`20348.587`), `MoveFileExW` on NTFS succeeded
  without `DELETE` on the held parent, failed with error 32 after adding only
  `DELETE`, and succeeded again after closing it. Sharing delete on the first
  handle was not sufficient: the rename's parent open did not share delete.
- Hold a read/traverse pin while editing. For cleanup keep a metadata handle
  alive while opening the exact name for deletion; require the original volume
  and file ID. Refuse a replacement or case alias. No recursive deletion,
  retry loop, or change to returned-file ACL checks or config publication.
- The original CLI/editor pair reproduced error 32 at the rename. On the same
  WinPE kernel under LocalService on NTFS, the repaired CLI passed the real
  editor transaction and left no drafts; SDK identity/spelling refusals and
  exact cleanup passed. ARM64 cross-linked only. The full private-network
  workspace gate passed all 13 phases. These are not hosted release binary
  or installer results.

### 84cc09f2 — select and exercise the packaged Windows product

- All 13 private-network workspace phases passed. Both Windows CLI/editor
  test targets cross-linked; the other four release suites cross-checked on
  x64. Local ARM64 product distribution built (SHA-256
  `fa4ff34d4c85a93eb3024fa8f112a20c0eab0dfda34d403e51f86b678e54a56d`),
  verified as PE32+ ARM64/UCRT with no external unwinder. Its filtered source
  predates only a test-only `pull_object.rs` lint cleanup. The x64 distribution
  and both native artifact executions were not completed locally.

### 950aa75d — bind Windows editor draft readback

- Hold the private draft directory through the edit. Check the returned file's
  exact name, identity and protected owner-only DACL; read and unlink by handle.
  No publication after a failed editor, malformed YAML or unsafe replacement.
  The external editor transaction passed on Linux and both Windows CLI/test PE
  pairs cross-linked. Native NTFS execution is tracked above.

### fd69afdb / 5d85d4c2 — qualify Mac release imports and installation

- [x] [Run 47315759940](https://github.com/abird-ai/zerogravity/actions/runs/47315759940)
  passed on Intel and ARM64 macOS: APFS allocation/refusal and CLI dry-run/apply/reopen,
  checksummed binary snapshot publication and alias refusal, attached daemon/MCP
  shutdown and the POSIX installer. The 4 KiB allocation guard is unchanged.
  Both prior-profile Windows executables and installers also passed.

### POSIX bootstrap installation postconditions

- Linux `file://` comparisons with `50cf62c9` reproduced three independent
  failures: empty or multiline `--version` accepted, identical non-executable
  bytes reported as installed, and `mv` placing a file inside a directory
  named `zerogravity`. Native Mac CI had not reached the installer.
- Verify the complete identity record and process exit before replacement.
  Reuse only an executable with the expected bytes; refuse directory targets
  and stage the final basename on the installation filesystem. The portable
  fixture checks refusal preserves the previous install and leaves no nested
  file; matching executable reinstalls retain the inode.

### 50cf62c9 / d1969224 — Native symlink and installer probes

- [Run 47287917068](https://github.com/abird-ai/zerogravity/actions/runs/47287917068):
  all builds, Linux/Nix checks and the actual Windows x64/ARM64 PowerShell
  installs passed. The installer waits for `--version` to exit before checking
  the status and identity; checksum and refused replacement cases remain gated.
- Both Mac runners passed all 11 source import tests. `O_SYMLINK` alone opens
  the metadata link without following it; [XNU rejects `O_NOFOLLOW` on that link](https://github.com/apple-oss-distributions/xnu/blob/xnu-11417.140.69/bsd/vfs/vfs_subr.c#L8314-L8316).
  The separate destination quota refusal kept the Mac artifact jobs red.

### d8e07e05 — Hosted desktop foundations

- [Run 47273911868](https://github.com/abird-ai/zerogravity/actions/runs/47273911868)
  passed the Linux Nix quality gate, all four desktop foundations, all builds
  and all Linux binary checks. Darwin native transport passed 15/15 per arch;
  Windows `fabric_artifacts` passed 5/5 per arch on local NTFS. Desktop
  artifact checks remained red; no release was published.
- [Earlier Nix failure](https://github.com/abird-ai/zerogravity/actions/runs/47242505429):
  restored pipeline YAML to Crane test inputs. [Subsequent failures](https://github.com/abird-ai/zerogravity/actions/runs/47251647509):
  confined a cgroup fixture to Nix CLI test children; removed the redundant
  Darwin HTTP half-close; narrowed Windows handle-relative directory reopens.
  Native jobs run independently of builds; any failed suite keeps its job red.

### Bind bootstrap checksums to the selected asset

- Both installers require one SHA-256 record naming the selected asset exactly
  before executing it. Release publication compares the sidecar bytes with
  `sha256sum` output. This detects packaging mistakes, not an untrusted origin.
- The real POSIX install and Linux PowerShell refusal checks passed. Windows
  x64/ARM64 CI now runs the installer against the produced executable; native
  execution and the common Windows product release remain unqualified locally.

### 025edd1a — Windows configuration and profile publication

- Saves stage owner-private bytes and atomically rename within the held
  directory. Stale checks and removal use that same directory; removal
  checks and deletes the same file handle. A failed preflight flush leaves
  the document alone; failure after mutation reports `publication_unknown`.
  CLI and SDK editors share one temporary draft and optimistic publication.
- Strict Windows x64/ARM64 checks and Linux config/profile lifecycles passed.
  The x64 Windows CLI under Wine read a config, refused a save whose staging
  ACL was not private (old bytes intact, no staging file) and removed a
  named profile with a successful directory flush. Native NTFS create,
  replacement and draft ACL checks remain open; no release feature change.
- All 13 isolated workspace phases passed across the original run and its
  continuation, including serving, native UI, acquisition, release and tooling.

### b054c701 — Windows private operational logs

- The remaining ten private-network workspace phases passed for the log writer
  and CUDA schedule continuation, including native UI, release PTY and installer.

- TUI, Web and explicit file logging create protected owner-only destinations
  and inspect the actual opened handles before use. Existing unsafe roots or
  files are refused, not repaired. Session rotation, retention and explicit
  append use the shared writer; no change to release features or model routes.
- Native Windows execution is still open. Wine returned an unprotected ACL
  with an additional SYSTEM grant for a newly created directory; the writer
  refused it before opening a log. This verifies refusal, not successful
  private logging on NTFS. Strict x64/ARM64 Windows facade checks passed.
  The shared rotation and retention regression passed on Linux and is
  selected on both native Windows runners.

### d5066d30 — Windows foreground pull controls

- Monitored online hub/Xet pulls accept Space to pause/resume and C to
  cancel the exact download on the original control plane. Redirected input
  is not consumed. Console Ctrl-C/Break keeps its existing handler; the
  monitor joins any pending input read and restores the original input mode.
  No change to transfer admission, nonmonitored providers or release profiles.
- An x64 Wine private console exercised both Space transitions, cancellation,
  stale-ID refusal, redirected-input refusal and exact mode restoration.
  Windows x64 and ARM64 acquisition CLI strict Clippy passed. Native Windows
  console and NTFS execution still require the configured runner. An extra
  Windows all-integration-target lint hit unused helpers in Linux-only pull
  test cases; this is not a product failure or an all-target lint pass.

### 158227cc — Preserve established cache locks

- Existing caches no longer recreate missing publication, protected activity
  or issued reservation locks. Fresh initializers still converge on the same
  lock; legacy v1 reads do not acquire a v2 activity lock. The Linux descriptor
  regression covers both missing locks, live readers, concurrent initialization
  and legacy publication. Windows x64/ARM64 strict artifact cross-checks passed;
  native NTFS qualification remains open.

### e8f91249 — Windows foreground run cancellation

- Ordinary CPU `run` uses one cancellation flag for redirected input, model
  loading, generation and interactive reads. A blocked reader is interrupted
  and joined before the Service retires. MCP retains its original pipe checks
  and completion path. Diagnostics keep default console handling.
- Windows x64 and ARM64 CLI binaries passed strict cross-Clippy with and
  without `product`. Both x64 builds passed the blocked-pipe regression under
  Wine with the writer held open. The native runner job includes that test;
  native Ctrl-C/Ctrl-Break delivery is still unqualified. The complete
  isolated Linux workspace gate passed. No release-profile change.

### 0f3c63ba — Offline cache observation

- A missing cache lists as empty. Inspect, verify and offline hub/component
  lookups no longer create its directories or choose a persistent quota.
  Missing contents under an existing root remain errors. The CLI reproduced
  the unwanted `policy.json` before the fix; afterward the root stayed absent
  and the original cached 0.8B snapshot still verified. No native desktop
  qualification or release-profile change.

### Release check source inputs

- The Nix source filter now includes the Gemma reference JSON and serving
  example YAML embedded by Cargo targets. The hosted Linux Clippy job had
  stopped before building desktop artifacts because it could not read the
  tokenizer JSON. The Clippy derivation's filtered source contains the
  original inputs; this is not a native Windows or macOS execution result.

### Dynamic musl Vulkan distributions

- Both optimized ELFs use `/lib/ld-musl-<arch>.so.1`, no RPATH, and import
  only `libc.so` and `libgcc_s.so.1`. Checksums cover the final assets. The
  explicit x86-64 installer selected and installed those exact bytes. Native
  Alpine software-ICD CI is configured for both architectures; not run here.
- x86-64 and AArch64 (QEMU) ran the stock musl binaries: actual loader,
  local cache publication, exact alias refusal, authenticated daemon/MCP
  identity and joined shutdown. Both generated the same one-token CPU GGUF
  response as the retained Linux reference. Under build pressure admission
  refused; both ran with unchanged settings after memory became available.
- The x86-64 musl TUI attached to the original GNU Service on its private
  socket. Configured and cached Qwen CPU output matched the host oracle;
  quit cancelled admitted work, both registrations unloaded exactly once,
  and the terminal and endpoint retired cleanly.
- On L5 the shipped x86-64 musl MCP client, with no GPU devices exposed,
  attached to a GNU daemon and ran the original Qwen3.5-0.8B on its exact
  CUDA registration. The 47+3 completion matched the direct HTTP text. Only
  the daemon owned GPU memory. The same Service unloaded the model; both
  processes exited 0, the endpoint retired and VRAM returned to 41 MiB.
  The scratch checker misread decimal-string usage after the successful
  request; the wire result and cleanup were verified directly.
- On X2 the same shipped musl client, with no GPU nodes exposed, ran the
  original Qwen3.5-0.8B on the GNU daemon's ready HIP registration
  (gfx1151). The 47+3 request returned `<think>\nThinking` with finish
  reason `length`. Exact unload left no registered model. Both processes
  exited 0, the socket retired, and VRAM returned to 274,452,480 bytes.
  This verifies service attachment, not a native musl HIP runtime or throughput.
- x86-64 reported the loader unavailable when absent. With only lavapipe,
  explicit-local Qwen Vulkan serving correctly refused the missing integrated
  adapter. On A1 the actual CLI found the loader and Radeon 890M PCI device;
  a separate musl RADV queue fill/fence/readback matched 1,024/1,024 words.
  Only 46.7 MiB local VRAM was available and the GGUF was absent there.
- On X2 the checksummed x86-64 release served the approved Qwen3.5-0.8B
  GGUF with Alpine musl/RADV and only the gfx1151 render node exposed. The
  model reported Vulkan on `0000:c6:00.0`. A greedy `/v1/completions` request
  for `Hello` returned `,` (1 prompt + 1 output token), matching the CPU run.
  SIGTERM joined HTTP handlers and inference workers; VRAM returned to its
  initial 274,452,480 bytes. This qualifies x86-64 serving, not ARM64 GPU
  execution, full-logit parity or throughput.

### Embedded Windows cache inspection

- TUI and Web Models share the host's existing snapshot and partial inventory,
  exact manifest inspection and payload verification. Cached GGUFs use the
  original loader; listing alone does not qualify a model. Aliases and removal
  remain unavailable on Windows; attached clients still follow host grants.
- Windows x64 linked; strict x64 and ARM64 cross-checks passed. Wine's actual
  Web API advertised inspect/verify, refused alias and both removal requests
  with 403 before cache access, and left the absent cache absent. Wine refused
  the filesystem for reads and required forced exit: native NTFS and shutdown
  remain unqualified. No release-profile change.
- The Linux embedded Web UI listed the original 0.8B GGUF snapshot,
  inspected its manifest, verified all three payloads, and generated `,`
  for raw `Hello` on CPU (1+1 tokens). Shutdown joined the loaded owner.
  The complete isolated workspace gate passed.

### Offline cached GGUF execution

- Windows CPU/Qwen builds route `run-cache` through the same verified
  snapshot leases and CPU loader as Linux and macOS. An offline miss no
  longer initializes a cache. No new reader, acquisition or model backend.
- On L5 the release-mode CLI generated `,` for raw `Hello` from the
  approved 0.8B GGUF and sidecars in a verified snapshot. Wine x64
  passed the CLI rejection test and refused the emulated filesystem on
  a populated cache. ARM64 cross-check and the full isolated workspace gate
  passed; native NTFS execution is open.

### Windows profile discovery

- `run`, model-aware `device inspect`, canonical `serve`, and session logs
  now use the same Windows home fallback as `config` and `profile`. With
  `HOME` and XDG overrides unset, the Wine x64 CLI read the selected user
  profile for both run and serve; the Web log landed under its `.local/state`.
  Windows ARM64 cross-check passed. Native Windows qualification remains open.

### Windows embedded UI acquisition

- Local TUI and Web owners use the existing Service for repository selection,
  preview, consent, progress and transfer control. No new model route, cache
  mutation privilege, release feature or attachment grant.
- Wine x64 Web previewed a pinned file selection offline without starting a
  transfer or creating a cache. Strict Windows builds covered x64 and ARM64
  CPU/Qwen/product, plus standalone x64 acquisition+TUI and acquisition+Web.
  Linux Web HTTP/action and attached terminal behavior passed.
- Real CPU smoke: the optimized x64 Windows executable under Wine generated
  one `,` token for raw `Hello` from the approved local Qwen 0.8B GGUF and
  original sidecars. Native x64 Linux musl produced identical bytes with the
  same settings. Direct local files, not NTFS cache validation or a vLLM
  performance comparison. No model download, GPU launch or release change.
- The complete isolated gate passed source, GPU, CPU, SDK, cache, references
  and CPU-product. The time limit interrupted serving; resume there, then
  cover native-protocol, native-ui, acquisition, portable-release and tooling.
  The focused Windows checks and assembled Linux Web/PTY checks passed.

### 352d7c6b — Windows terminal ownership

- Retain and restore the original console input and output modes on keyboard
  quit and partial setup. Crossterm's default cooked input is not the caller's
  initial mode; VT output must be restored after the last screen write.
- One attached TUI on a private Wine x64 console entered raw mode, read `q`
  and restored both non-default modes. The original MCP Service stayed live
  until stdin EOF. Linux PTY restoration passed. Wine's null desktop supports
  console modes; targeted Ctrl-Break still failed there. Native results open.
- Wine x64 also served MCP with CREATE_NO_WINDOW and DETACHED_PROCESS pipes.
  Retained-source reopen after pathname replacement still requires native
  NTFS. Wine returned a different file ID; keep rejecting it, not reopening
  unverified names. No file-by-ID fallback (also unsupported under Wine).

### c05baef8 — Windows MCP stdio and attached UI

- Windows source `product` builds host MCP, TUI and Web through the original
  Service/Client. Keep acquisition, cache maintenance and model capabilities
  independent of native transport availability. No release-profile change.
- MCP accepts separately inherited synchronous blocking byte pipes. Bounded
  workers own duplicated handles, drain accepted output on EOF, cancel blocked
  IO and join before Service retirement. No inherited pipe mode changes.
- Wine x64 exercised embedded MCP and competing automatic peers, discovery,
  actual replies and clean EOF. With stdin held open and stdout unread, MCP
  reported its output deadline and exited in about five seconds. A live Web observer
  read the original Service ID without reading local policy, but failed its
  targeted Ctrl-Break exit deadline. No native console or terminal claim.
- Strict CPU/Qwen/product Clippy passed for Windows x64 and ARM64, including
  the CLI process and attached Web tests. Native/MCP/TUI/Web compiled for
  both Mac architectures. Linux product process, TUI and Web lifetimes
  passed (4/10/6); the native SDK suite passed (14).
- Native CI exercises the product process and Web attachment cases on both
  Windows architectures. Native Windows/NTFS, ConPTY terminal restoration
  and macOS/APFS execution remain open.
- Complete isolated gate passed source, default CLI checks, GPU discovery
  and Qwen CUDA/CPU route classifications; timed out compiling the next
  GPU feature combination. No full-gate pass or physical inference claim.

### 8196590b — POSIX socket publication

- Concurrent Linux auto-bootstrap exposed the socket's initial mode before
  chmod. Bind off-name, verify the inode and mode, and publish without
  replacement. No retries on unsafe endpoints or process-wide umask change.
  Simultaneous startup and foreign-socket refusals passed ten repeated
  Linux runs after the fix.

### a3675b86 — Windows native SDK and daemon

- [x] Share the HTTP/SSE and typed control owners over local-only, SID-scoped
  Windows pipes. Validate the protected owner-only DACL on actual handles.
  First-instance creation and a single-instance reservation preserve exclusive
  ownership through Service cleanup. No PID lookup, TCP or embedding fallback.
- Windows x64 and ARM64 strict SDK/CLI cross-checks passed (native-only and
  CPU/Qwen/product). Linux control/native/process regressions passed. Wine x64
  passed the SDK private-pipe refusal and full reservation/attach/retire case;
  the actual daemon served fixed grants and settings, but did not join on
  targeted Ctrl-Break. An independent Win32 process-group probe also received
  no handler callback under Wine. Do not infer native console qualification.
- Release CI runs the Windows SDK and process lifetime fixtures on both
  architectures and Darwin peer tests on both Macs. Native results unobserved.
  Keep Windows product release gated; MCP stdio and attached UI remain open.
- The full isolated gate passed source, default CLI compilation/Clippy and
  both GPU discovery tests. Stopped in the GPU phase while building the
  Qwen CUDA serving tests at the turn limit; no full-gate pass.

### 04e4697f — Windows ARM64 standalone linkage

- [x] Link the MinGW unwinder into the optimized ARM64 executable. Verified
  the distribution checksum, ARM64 PE header and imports: only Windows
  system DLLs/API sets, no libunwind.dll or vendor GPU DLL. No ARM64 HIP.
  Native Windows startup remains pending; PE inspection is not execution.

### 370a6e74 — Windows cache integration: SDK, CLI and verified source

- The shared SDK exposes explicit pull, cancel/control, metadata and exact
  snapshot verification on Windows. Cached GGUF and Safetensors consumers
  read the original held objects with independent cursors, admission and
  owned-byte authentication. NTFS window reads rehash the requested chunks;
  timestamps alone cannot authorize reuse. No new model execution claim.
- CLI cache discovery and publication use the same XDG root, including
  USERPROFILE when HOME is absent. Explicit Windows acquisition builds
  support `model pull` and provider previews; console cancellation and
  terminal receipt use the original transfer owner. Secret inputs via stdin,
  not filenames. No Windows by-name, reclamation or local HF import grant.
- Native runner matrix now exercises the Windows release's cold cache listing
  plus canonical NTFS publication, retained leases, the owned source bridge
  and SDK acquisition/verification. Native runs have not been observed here.
- Linux exercised actual SDK publication/verification, owned-source mutation,
  window staging and lifetime (64 passed). Windows x64 GNU and ARM64 gnullvm
  strict CLI/SDK cross-checks covered the selected cache/source tests, CPU,
  Qwen and product features; both architectures linked the canonical fixture.
  Wine x64 exercised the actual CLI signed-URL preview (redacted, no cache),
  path refusal and held-cursor isolation. Wine's `ReOpenFile` returned the
  *replacement* ID after rename. The reader checks the full volume/file ID
  and refuses it; Wine does not pass the native positive retained-file case.
  Do not loosen cache admission or accept a different inode. Nine other
  indexed-shard cases passed under Wine.
- Both optimized Windows distributions built; both PE architectures and
  SHA-256 sidecars verified, no mandatory vendor GPU imports. x64 started
  under Wine; doctor refused the emulated cache filesystem. ARM64 imports
  LLVM-MinGW's `libunwind.dll`, absent from the single-executable asset:
  resolve the unwind linkage and check clean native startup before release.
- The isolated assembled gate passed source, HIP/Vulkan qualification
  compilation and the production CUDA transport check. Stopped during the
  default CLI GPU checks at the turn limit. Full gate and native Windows
  and Mac qualification remain open. No GPU launch or model acquisition.

### fix(cuda): explain unbound Cargo hosts on NixOS

- [x] On L5 the unwrapped build selected cudarc's 13.4 fallback; the running
  host lacked the SDK/driver library path. The default native dev shell built
  against 12.9 and observed the RTX 3060 (SM86, ordinal 0). No driver change.
- [x] Fresh hosts with empty config used Auto to load the cached original Qwen
  0.8B and 2B on CUDA in 174s and 429s respectively. Each exact registration
  generated one token, unloaded and retired. No model download or AMD launch.

### 8a9ba962 — GPU lifetime closeout and authenticated provenance

- [x] Original Qwen loaded-model diagnostics report the authenticated
  immutable snapshot digest, derived once from the same retained
  descriptor manifest after source authentication. Applies to HIP and
  CUDA; no extra source IO or selection-derived identity. The original
  host-only source/tokenizer ownership test passed with the cached
  0.8B (1/0/0, 79.19s).
- [x] Final native package at 8a9ba962 built normally on both L5 and X2
  with unchanged dependency resolution. Each isolated Web control host
  passed 0.8B→2B→0.8B with the exact per-registration snapshot digest,
  11+3 tokens/expected continuation, explicit/Auto placement, stale
  invoke/unload refusal and joined retirement. Final idle VRAM exactly
  37 MiB on L5 and 274452480 bytes on X2; no compute owners. Earlier
  27B switching evidence remains applicable to the unchanged HIP
  lifecycle. Both local target/native-package links now reference the
  validated build; no installation/deployment or host configuration
  change. Logs target/{l5,x2}-gpu-reuse-final-physical.log on their
  respective hosts; native build logs target/gpu-reuse-final-nix.log.
- [x] Complete assembled workspace gate: prior unchanged dependency
  isolation and CPU Clippy passed; exact resumed suffix passed all 319
  Rust suites (2608/0/110), portable CPU release, real PTY/Web fixtures,
  installer and script checks. Revalidated formatting, architecture and
  the complete GPU prefix on the final source (8 Rust suites 26/0/2,
  all feature boundaries and strict default Clippy). Total 327 suites:
  2634 passed, 0 failed, 112 explicit ignores. Separate actual source
  owner test above is not counted in the gate. No unfinished stage
  remains. Logs target/gpu-reuse-gate-resume.log,
  target/gpu-reuse-final-prefix.log and target/gpu-reuse-source-owner-test.log.
  Earlier canceled attempt remains historical evidence, not a pass.

### 3d0b1404 / 9c08ff3b — CUDA reload admission

- [x] Ordinary same-process CUDA reload: preserve stable 5 GiB physical
  ceiling and 512 MiB compiler allowance; fit only the model envelope
  against post-headroom availability, then the existing actor's live
  observation and exact source planner. A discovery-side shrink does
  not add a second headroom charge. Original compiler context retained,
  not repriced or released. No fallback after selected-route error.
  Native L5 package 3d0b1404 passed three 0.8B loads and
  0.8B→2B→0.8B (Auto and explicit CUDA, all 24 layers), 11+3 tokens and
  same continuation, stale invoke/unload rejection. On second mixed
  load the actual model cap narrowed from 4831838208 to 4798277223 bytes;
  post-unload VRAM 155 MiB; final 37 MiB/busy0/no compute owners exactly.
  Logs L5 target/l5-cuda-reload-{physical,mixed}.log. Follow-up 9c08ff3b
  reuses the equivalent existing live-fit helper and adds regression
  coverage. Neither headroom nor qualified architecture bounds changed.
  Auto discovery establishes possible capacity; exact model fit remains
  the source planner's authority.

### 11ae77f7 — HIP physical context reuse

- [x] Ordinary same-process HIP load/unload/reload: stable physical
  registration separate from per-model admission; one source-neutral
  context/compiler/queue owner, fresh scoped native set and original
  arbiter lease per model. Drain deferred allocator frees before closing
  the model namespace. Retain the original context charge; fence and
  retain on uncertain cleanup. Existing strict attestation unchanged.
  The 11ae77f7 ordinary X2 package passed 0.8B→2B→0.8B and
  0.8B→27B→0.8B with default headroom, all 24/24/64 layers on the same
  physical GPU, 11+3 tokens and the same raw continuation each time.
  Extended case rejected stale invoke/unload IDs without affecting
  the new registration. Typical small-model post-unload VRAM ~449 MiB;
  the 27B release has delayed observed driver reclamation (~14.65 GiB
  at immediate unload observation), but next model admitted and retired.
  Exact final 274452480 bytes/busy0/no KFD owners for both sequences.
  Logs X2 target/x2-hip-reuse-{physical,large}.log. No simultaneous
  multi-model execution, extra-device bootstrap or new numerical claim.
  Preserve fixed-budget SDK/qualification paths and source identity.

### 9a7f5e1e — X2 native launch

- [x] X2 ordinary native ROCm launch qualification (28 Nov user
  direction: X2 primary ROCm execution host). Exact L5 dcfa8fde source
  synchronized by incremental Git bundle, no source authored on X2.
  Normal Nix realization built the same package output as L5
  (48c00b22 source, target/native-package); no lock, trust, driver or
  SDK overrides. Existing Qwen snapshots only. Physical gfx1151,
  PCI 0000:c6:00.0, 96 GiB VRAM, isolated Web control host, ordinary
  numerical policy, default headroom, no device-mib override, context
  1024/active 1/output 3. Explicit ROCm 0.8B, Auto 2B and explicit
  ROCm 27B each loaded, generated 11+3 tokens (raw "Continue: 1, 2, 3,"
  → " 4,", length), and unloaded. All 24/24/64 layers on the AMD
  GPU; observed loaded VRAM 2508787712/4547153920/56435105792 bytes.
  Cold load actions 19.009/23.859/153.301s (canaries, not performance
  comparators). Each host retired; final 274452480 bytes/busy0/no KFD
  owners, exact initial idle. 0.8B success was part of the rejected
  sequential reload test below; 2B/27B fresh-process runs exited 0.
  Logs on X2: target/x2-native-launch-build.log,
  x2-native-launch-physical-retry.log, x2-native-launch-2b.log,
  x2-native-launch-27b.log; per-case results and physical receipts in
  matching run directories. No backend optimization or PS-F1 promotion.

### 48c00b22 / dcfa8fde — native launch environment

- [x] L5 native launch environment follow-up: default x86-64 Linux Nix
  development shell shares the ordinary package GPU runtime closure;
  explicit portable shell remains CPU-only and GPU benchmarking inputs
  remain in the optional gpu shell. Actual shell realization and full
  native Cargo build passed, with no lock changes. The raw launch with
  SDK/loader variables stripped reproduced the three user errors on the
  exact cached 0.8B. Actual signed 48c00b22 package is realized at
  target/native-package (native release, unchanged dependencies).
  Fresh Auto and explicit CUDA each generated 11+3 tokens, joined
  retirement, 14.711s and 14.356s action durations (canaries, not perf).
  Corrected default dev shell also generated 11+3 tokens and retired
  (unoptimized 185.329s). Explicit ROCm reached physical admission and
  refused 9885299712/8870966887 bytes, not missing libraries. Final idle
  NVIDIA37MiB/0%, no compute owners. User launch command/log are outside
  connector read scope; reproduction is independent. Use ordinary nix
  run or nix develop, not the unwrapped Cargo binary. No host changes.

### 25Oct evidence records — `docs(plans)` (this commit)

- [x] User-requested obsolete checkout cleanup:43 registered +5 redundant
  extracted trees retired after source/evidence preservation; branch refs and
  active/reference/build trees retained. ROOT reverified all44 new archives and
  four preexisting extract archives; main/rootREADME unchanged.
  Recovery and remaining live scope.

- [x] Retire nine more obsolete trees: all source/evidence and Git metadata
  preserved; ROOT compared all18 TAR archives against actual source before
  removal. Two large transport archives retained by same-inode hardlinks,
  without duplicate copy/rehash. Eight registrations remain: main, five active
  candidates and two reference roots still consumed by current checks.
- [x] Remove29 obsolete merged local branches in one atomic old-OID transaction.
  ROOT verified actual ancestry/ownership and exact final refs; packed refs,
  all29 reflogs and recreation commands preserved. Seven protected heads remain;
  main/source/index/config/README, active/reference trees and remotes preserved.
- [x] Retire two historical Git registrations and their remaining merged local
  branch25Oct. Verified recovery copies and renamed originals; preserve all
  ordinary reference files at their existing paths. Cumulative30 local branches
  removed; six registered trees/heads remain (main plus five active candidates).
  Main HEAD/index/rootREADME and all13 other resolved refs unchanged.

- [x] Retire the five active lane units' trees and branches; their source is
  integrated (`8f01635`..`68e13a8`, full CPU gate rc0 25Oct). Keep three donor
  drafts until their work is recovered; preserve lane-unique evidence first.
  DONE25Oct: trees and branches retired; unique evidence preserved under
  Git history (SHA256SUMS + RECORDS.md);
  OLD-OIDs recorded; donor/reference trees kept.



### `ef9cffd413df` — assembled feature gates and platform scope

Related source commits: `4bc7c429d585` (vendor-hip-runtime), `63583681ae8c` (gpu-native-policy-identity).
Aggregate source21 qualification applies to the assembled tree; no per-commit
build or general model/backend grant. Historical failures keep their source scope.

- [x] Reviewed implementation and existing bounded validation committed.

### 1af2ac4

- [x] NixOS module eval check evaluates a complete base system (root filesystem and boot loader) so the whole-system assertions hold on current nixpkgs-unstable; the CI `quality` job was failing at this evaluation.

### 6d74f76

- [x] Cohesive workspace, ordinary CPU/product packaging, one shared GPU library and accepted narrow original-model vertical slice.
- [x] These completed slices do not mark every original P00–P23 goal complete.

## Tests and verification

- [x] Separate full native Cargo CLI product from explicit portable CPU
  Nix/cross-release assets. Full native source build/install uses the
  production default; L5 isolated linked debug launch/version/help/doctor
  and native/Web smoke verified. Existing portable feature selections stay
  unchanged. Loader availability and qualified execution are distinct from
  compiled features.
- [ ] Future all-backend distributed native artifacts: qualify toolchain,
  runtime library availability, target linkage and installer authenticity
  independently of the existing portable CPU releases; no silent change to
  those release definitions or claim of cross-target execution.

- [x] Ten [distribution binaries](../../../docs/DEVELOPMENT.md#linux-gnu-and-desktop-releases):
  [hosted run 48968949223](https://github.com/abird-ai/zerogravity/actions/runs/48968949223)
  at `bc1a38b6` passed all builds and native jobs. Prior workflow, no publication.
- [x] Release rehearsal (14 Dec): assembled those ten unchanged binaries and
  sidecars with `scripts/assemble-release.py`. Checked headers, version,
  hashes and native imports (no mandatory CUDA/HIP/Vulkan libraries).
  Installed the x86-64 static musl asset offline; exact bytes and version.
  CycloneDX 1.6 schema passed for 756 Cargo/npm source components. No
  linked-library, license-audit or device qualification claim.
- [x] Actual workflow shell with a stub publisher: 29 individual files;
  stable and prerelease flags, tag mismatch, moved tag, existing release,
  corrupt metadata, missing and misnamed sidecar checks passed. Nix
  actionlint, shellcheck and nixfmt passed. L5 private-network
  `scripts/check.sh` passed all 13 phases (14 Dec, 00:13–00:22 Singapore).
- [x] Channel checks (14 Dec): piped POSIX installer, version pins, missing
  dev, invalid selector, interrupted script and existing installer checks.
  PowerShell 7 on Linux used stub HTTP responses and a local executable
  for both channels, pins and missing-channel refusals, not native Windows.
  Workflow shell with stub GitHub CLI: dev commit target, stable and RC
  flags, exact install links, moved ref, stale manifest, existing release
  and existing dev tag refusals. Nix actionlint and shellcheck passed.
  All 13 private-network `scripts/check.sh` phases passed, 00:44–00:52
  Singapore, including the installer against the real portable CLI.
- [x] Commit pins (14 Dec): GitHub expanded `abdef29a` to the expected SHA.
  Offline POSIX and PowerShell 7 (Linux) fixtures checked short/full SHAs,
  dev and version-only releases, and rejection of a matching version with
  the wrong manifest commit. PowerShell also rejected missing releases and
  HTTP 503. Nix ShellCheck passed.
- [x] Windows x86-64 cross-build repair (14 Dec):
  [first dev run](https://github.com/abird-ai/zerogravity/actions/runs/49137631359)
  at `abdef29a`: 14 passed; Windows x86-64 alone failed (E0609).
  Portable validation, packaging and publication skipped. Matched the paged
  KV append snapshot helper to its Linux-only HIP field and caller.
  L5 `.#dist-windows-x86_64` built; PE x86-64 and SHA-256 verified.
  Private-network `scripts/check.sh` passed all 13 phases with the fix
  and installer changes (01:43–01:57 Singapore). The next run at
  `e9da0efb` lost its macOS ARM64 runner before any steps (hosted capacity).
- [x] [First automatic dev prerelease](https://github.com/abird-ai/zerogravity/releases/tag/dev-178c8cd4e6230a962bf3b4a2823a6c478bad42a5)
  (14 Dec, 03:13 Singapore): [25/25 jobs](https://github.com/abird-ai/zerogravity/actions/runs/49145742855)
  at `178c8cd4`, including Windows x86-64, native installers, package
  and publication. Public tag, release target and manifest match the
  tested commit. Prerelease only; stable latest API returned 404.
  Anonymous downloads: 29/29 asset sizes and GitHub digests matched,
  aggregate checksums and 11 sidecars exact. Manifest covers all ten
  binaries; CycloneDX 1.6 matched all 756 source-lock components.
- [x] Both raw installers matched the release and tested source. L5 Linux
  x86-64 installed the default GNU executable in fresh directories, exact
  bytes and `zerogravity v0.1.0`. Explicit dev, full tag, full SHA and
  `178c8cd4` left the installed file unchanged. PowerShell 7 on Linux
  resolved the public default, downloaded and verified the Windows x64
  binary, stopping before PE execution. Native x64 and ARM64 Windows
  CI installed the built assets from loopback and rejected bad sidecars.
- [ ] Test enabled NixOS service lifecycle and runtime-secret handling after serving is implemented; the currently disabled service definition and module evaluation are not a running-server claim.
