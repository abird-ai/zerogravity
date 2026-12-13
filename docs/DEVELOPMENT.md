# Development, builds and release definitions

Use [CONTRIBUTING.md](../CONTRIBUTING.md) for contribution and AI-assisted plan
authorship, [AGENTS.md](../AGENTS.md) for repository boundaries, and the
[plan index](../.agents/plans/TODO.md) for current implementation and test work.
The architecture is described in the [engineering specification](ENGINEERING_SPECIFICATION.md).
This guide describes the checked-in build interfaces; it does not certify every
platform, model or release target.

## Install the CLI

### Quick install

Run the command for your platform to install or update ZeroGravity.
The default channel is **`dev`**.

**Linux / macOS**

```sh
curl -fsSL https://raw.githubusercontent.com/abird-ai/zerogravity/main/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://raw.githubusercontent.com/abird-ai/zerogravity/main/install.ps1 | iex
```

The `main` in the URL selects the installer script, **not** the release channel.
To choose a channel explicitly, download and review [install.sh](../install.sh)
or [install.ps1](../install.ps1), then run:

| Channel | What gets installed | Linux / macOS | Windows PowerShell |
| --- | --- | --- | --- |
| `dev` (default) | Latest tested build published from the `main` branch | `sh ./install.sh dev` | `.\install.ps1 -Channel dev` |
| `main` | Latest stable release | `sh ./install.sh main` | `.\install.ps1 -Channel main` |

For **stable** with the one-liners above, replace `| sh` with `| sh -s -- main`
or set `$env:ZEROGRAVITY_CHANNEL = 'main'` in your PowerShell session.
Until the first [stable release](https://github.com/abird-ai/zerogravity/releases),
`main` stops with an error rather than installing `dev`. To pin a specific
build, see [release installers](#release-installers).

Both installers select the executable for your system, verify its SHA-256
and reported version, and leave a matching installation unchanged. Add
`~/.local/bin` to `PATH` if needed. No models or services are installed.

### Run

Run `zerogravity doctor` to check your runtimes, then follow the
[Quick start](../README.md#quick-start) to run a local model or open the UI.

### Build from source

To build the portable CPU CLI with the terminal and Web interfaces, use
Git and the repository's Rust toolchain:

```sh
git clone https://github.com/abird-ai/zerogravity.git
cd zerogravity
cargo install --locked --path crates/zerogravity-cli \
  --no-default-features --features cpu,model-qwen35,text,tui,web
zerogravity --help
```

Cargo builds an optimized executable and installs it in `$CARGO_HOME/bin`
(default `$HOME/.cargo/bin`); keep that directory on PATH. This build runs
supported local Qwen3.5 text models on CPU. GPU backends, acquisition and inference
serving use the full native build below and its runtime dependencies.
No model weights are downloaded by installation.

## Local Rust development

The [toolchain](../rust-toolchain.toml) pins Rust 1.95.0 with rustfmt and Clippy.
The virtual [workspace](../Cargo.toml) has one Cargo.lock and one package-version
authority. Its default members are the library facade and CLI. The CLI default
feature is `all`: every current production model/backend plus acquisition,
serving, TUI and Web. The embedded library facade keeps its smaller CPU/Qwen3.5
defaults. Production features do not select diagnostic or qualification tools.
The full native CLI needs the applicable build/runtime dependencies for the
enabled backends; compilation alone does not qualify a device or model route.

From the repository root, with the locked crate sources already available:

```sh
cargo build --release --locked --offline -p zerogravity-cli
cargo run --locked --offline -p zerogravity-cli -- --help
cargo run --locked --offline -p zerogravity-cli -- --version
cargo fmt --all -- --check
```

Source installation uses `cargo install --locked --offline --path crates/zerogravity-cli`.
The sole product executable is `zerogravity`; argument handling and text output
belong to the [CLI package](../crates/zerogravity-cli/README.md).

After moving or copying a checkout, regenerate affected build/test outputs or
use a fresh Cargo target directory. Integration tests can embed an absolute
`CARGO_BIN_EXE_zerogravity` path from the old checkout even when the current
binary runs correctly. Such caches are disposable build inputs, not retained
test evidence; keep model and SDK directories outside any cache cleanup scope.

Run the complete repository gate with the approved cached inputs and actual
user/network isolation:

```sh
CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
```

The same gate can be run in bounded, explicit phases when the execution
environment imposes a job deadline:

```sh
bash scripts/check.sh --list-phases
CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py \
  --require-private-network -- bash scripts/check.sh --phase cache
```

Repeat `--phase NAME` to select multiple phases; they execute in the normal
gate order, once each. Each phase reports its own successful completion.
An explicit selection is a partial gate, never a full-pass declaration.
Run every applicable phase on the same source state to assemble full
evidence. The default invocation preserves all checks and their order.
The loopback ownership check also runs before resumed network tests.

[check.sh](../scripts/check.sh) selects CPU owners, optional cache/acquisition
tests and Web-only isolation explicitly, alongside the separate full-native
production check and strict lint. A workspace-wide `--all-features` check also
selects GPU diagnostics and is not equivalent to the normal production default.
The native Cargo build/install above is the full-product source path; the
explicit CPU Nix/cross-release definitions below remain portable artifacts,
not a claim of an all-backend distributed release. Trained-model and physical
device tests require actual fixtures, permissions and qualified scope; ordinary
builds and source-free tests do not replace them.

For a smaller or portable product, select features explicitly. For example,
the CPU-only CLI (the portable Nix/release choice):

```sh
cargo build --release --locked --offline -p zerogravity-cli \
  --no-default-features --features cpu,model-qwen35,text,tui,web
```

Or the Vulkan text frontend:

```sh
cargo build --release --locked --offline -p zerogravity-cli \
  --no-default-features --features model-qwen35,text,vulkan
```

CUDA and HIP are included in the CLI default; narrower builds can choose
`cuda` or `hip` explicitly with `--no-default-features`. Both require their
applicable native runtime/toolchain setup. Follow the [GPU library runbook](../crates/zerogravity-gpu/README.md)
for backend-specific builds, source/physical limits and downstream Cargo patches.
The [qualification tool](../tools/gpu-qualify/README.md) is separate from the
product. There is no independent probe workspace or second lockfile. Optional
backends, native LLVM code generation and vendor SDKs have distinct requirements;
an offline Cargo flag alone cannot prevent a dependency build script from using
the network. Keep actual network isolation and applicable acquisition authority.

### Optional CUDA attention providers

The ordinary GNU/Linux CUDA build includes loaders for two optional BF16,
head-width-256 providers. Cargo does not compile the external kernels or link
`cudart` or the C++ runtime into the CLI. Build the shared libraries separately
with `nix develop .#gpu -c bash scripts/build-cuda-attention-providers.sh "$PWD/target/cuda-providers"`.
The optional second argument selects `flash-attn` or `flashinfer`.

On the Linux SM86 reference route, `run` and `serve` accept two independent
host settings. Each must be an absolute path to a trusted native library;
its dependencies are trusted too. Neither path comes from a model or request.

| Setting | Single-request operation | Required provider |
| --- | --- | --- |
| `ZEROGRAVITY_FLASH_ATTN_LIBRARY` | Prefill | FlashAttention 2, v3 ABI |
| `ZEROGRAVITY_FLASHINFER_LIBRARY` | Decode | FlashInfer tensor-core MMA, v3 ABI; four query heads per KV head |

An unset phase and all cohort operations use the built-in kernel. Explicit
selection fails at load on a stale ABI or incompatible device/geometry;
there is no silent fallback. Rebuild older DSOs with the command above.
FlashInfer MMA needs 96 KiB of block-local shared memory, but no global
partition workspace or merge. Its v2 SIMT kernel remains available for
standalone diagnostics; its softmax reduction differs from the SM86
reference, and it is **not** a substitute for v3. On the qualified
Qwen3.5-0.8B / RTX 3060 serving workload, built-in decode had lower client
inter-token latency than v3. Leave the variable unset for the default.

Both v3 kernels check visible raw scores. The resident output check reports
nonfinite BF16 results on the same status word. For the original Qwen3.5-0.8B
logits and committed-state comparison, see
`scripts/qualify-qwen35-cuda-prefill47-decode48-50.sh --help`.

## Nix development and native checks

The [flake](../flake.nix) pins nixpkgs, crane and rust-overlay. Native dependency
builds, packages and checks are separate derivations. On x86-64 Linux the default
package and app select the full native runtime; `.#portable` selects the CPU
build. See [the native package guide](CLI.md#native-nix-package) for launcher and
runtime-library details.

```sh
nix develop
nix build .#zerogravity
nix run .# -- --version
nix flake check
```

Nix can fetch declared inputs and toolchains that are not already present.
These commands are not an instruction to acquire unapproved models or SDKs.
Git selects the flake snapshot. The [Cargo fileset](../nix/source.nix) then
selects workspace inputs from `Cargo.toml` plus reviewed vendor trees, embedded
assets and fixtures. Add inputs outside those trees explicitly. Crane still
owns vendoring and dependency artifacts; the dependency build keeps real path
patches and platform sources. Local Cargo success does not establish a Nix,
cross-target or installed-service pass.

### Native runtime validation

On x86-64 Linux, validate the installed GPU package and its exact SDK closure:

```sh
nix build .#checks.x86_64-linux.native-runtime
nix build .#checks.x86_64-linux.source-integrity
```

The native-runtime check runs both the installed launcher and its underlying
ELF after removing SDK and dynamic-loader environment overrides. It checks
actual CUDA NVRTC, HIP/HIPRTC, rocBLAS and Vulkan loading against the packaged
manifest. It does not require a physical GPU or claim device execution
qualification. A missing host NVIDIA driver is allowed in this hardware-free
check.

For a physical ROCm smoke test, use the full native package's underlying ELF
on a qualified AMD execution host with an already approved, cached original
Qwen3.5-0.8B snapshot. Run the existing isolation harness; on a connector
whose outer sandbox shares networking, add the private child namespace as
described in AGENTS.md.

```sh
nix build .#zerogravity
bin="$(realpath result)/bin/.zerogravity-wrapped"
python3 scripts/native-gpu.py --require-private-network -- \
  env -u ZEROGRAVITY_RUNTIME_MANIFEST -u CUDA_PATH -u CUDA_HOME \
      -u ROCM_HOME -u ROCM_PATH -u HIP_PATH -u HIP_DEVICE_LIB_PATH \
      -u ZEROGRAVITY_CUDA_CCCL_INCLUDE -u LD_LIBRARY_PATH \
      "$bin" --offline --interactive never --progress never \
      run-rocm qwen3.5-0.8b --prompt hello --max-tokens 2 --context 512
```

Repeat with `--numerical native` and `--max-tokens 4` for the qualified
native numerical route. Check process success and GPU resource retirement.
Do not implicitly acquire missing model files.

Validation on the native Nix closure (CUDA 12.9 / ROCm 7.2.3):
wrapper and direct ELF library loading, physical Qwen3.5-0.8B CUDA
inference on L5, and both source and native numerical ROCm inference on X2
passed without SDK environment overrides. GPU usage returned to baseline
(within the observed allocator variance). These are bounded smoke tests,
not comprehensive numerical or throughput qualification.

The assembled workspace gate passed across the original run and resumed
phases, including reruns of the corrected feature configurations.
Keep the default full gate; use named phases only for bounded execution
or targeted recovery. The x86-64 GNU release build and startup/installer
checks also passed in an isolated Debian 12 build root. The optimized ARM64
GNU cross build against a Debian 12 sysroot passed ELF ABI and SDK-free
startup under QEMU. For native runner coverage, see [release CI](#github-release-pipeline).

A plain full-feature Cargo build, without the packaged runtime manifest
or SDK environment overrides, also resolved the active Nix profile's CUDA
13.5 and ROCm 7.2.4 split outputs. CUDA inference passed and Vulkan's
loader opened successfully. The system ROCm installation was discovered
but its LLVM dependency requires GLIBC_2.44, unavailable in the running
glibc 2.42 process. Use a compatible native closure in that case; do not
mix glibc versions or treat discovery as execution qualification.

## Linux GNU and desktop releases

**Install one executable for your OS and architecture.** The six default
assets cover x86-64 and ARM64 Linux, Windows and macOS. Pick the regular
Linux binary on glibc systems; the four musl variants are alternatives,
not extra files. No separate NVIDIA or AMD edition is required. The CLI,
terminal and Web interfaces ship together. Model weights and GPU drivers
and libraries do not. Use `zerogravity doctor` to inspect runtime availability.

The primary Linux assets use the native GNU ABI. CI builds them in Debian 12
(glibc 2.36), without vendor SDKs or a GPU. The build helper checks the
ELF interpreter and required glibc symbol versions. It rejects build-local
RPATH/RUNPATH and GPU DT_NEEDED entries. The cold startup check additionally
verifies the workspace version, CPU inventory, expected compiled backends
and actionable runtime failures with a clean SDK environment. It runs
before the release asset and checksum are materialized.

The full-feature x86-64 release built with Rust 1.95.0 in Bookworm, using
the normal optimized profile and locked offline Cargo inputs. The tested
ELF requires GLIBC_2.35 and GCC_4.2.0; its only startup dependencies are
`libc.so.6`, `libm.so.6`, `libgcc_s.so.1` and the GNU loader (Debian
`libc6` and `libgcc-s1`). The supported build baseline remains glibc 2.36.
No vendor SDK, C++ runtime or OpenSSL shared library is a mandatory startup
dependency. Vendor GPU libraries and their transitive dependencies remain
external. Cold diagnostics and the POSIX installer fixture passed without
GPU runtimes. This establishes GNU packaging and startup, not physical
GPU execution for this distribution artifact.

The full-feature ARM64 release also cross-linked with Rust 1.95.0 and
the digest-pinned ARM64 Bookworm image's GCC 12/glibc 2.36 sysroot, using
Clang/LLD and the normal optimized Cargo profile. The ELF requires
GLIBC_2.34, uses the standard ARM64 interpreter, and has no RPATH/RUNPATH
or mandatory GPU library imports. Cold version/help/diagnostics passed
under QEMU in the isolated Bookworm root. The cross-built artifact and
checksum were materialized locally; this is not a native ARM64 runner
result. The earlier Windows x86-64 GPU-enabled artifact also passed cold
diagnostics under Wine; ARM64 static musl passed under QEMU. All four
GPU-enabled desktop cross builds had verified formats and checksums.

| Asset | ABI / compiled scope |
| --- | --- |
| `zerogravity-linux-x86_64` | x86_64 GNU, full production features |
| `zerogravity-linux-aarch64` | ARM64 GNU, full production features (CPU, CUDA, HIP, Vulkan) |
| `zerogravity-linux-x86_64-musl` | x86_64 static musl, CPU/Qwen3.5 and product facilities |
| `zerogravity-linux-aarch64-musl` | ARM64 static musl, CPU/Qwen3.5 and product facilities |
| `zerogravity-linux-x86_64-musl-vulkan` | x86_64 dynamic musl, CPU/Qwen3.5, Vulkan and product facilities |
| `zerogravity-linux-aarch64-musl-vulkan` | ARM64 dynamic musl, CPU/Qwen3.5, Vulkan and product facilities |
| `zerogravity-windows-x86_64.exe` | x86_64 MinGW, CPU/CUDA/HIP/Vulkan |
| `zerogravity-windows-aarch64.exe` | ARM64 LLVM-MinGW, CPU/CUDA/Vulkan |
| `zerogravity-macos-x86_64` | x86_64 Apple, unsigned CPU/Vulkan, shared product facilities |
| `zerogravity-macos-aarch64` | ARM64 Apple, unsigned CPU/Vulkan, shared product facilities |

The table specifies release build features, not qualified execution routes.
GPU libraries remain external to the release binaries. CUDA/HIP source-resident
model-specific routes currently have Linux-only implementations; enabling the
backend elsewhere does not remove those restrictions. AMD's Windows HIP SDK
currently targets x86-64, not ARM64. macOS Vulkan uses an installed Vulkan
loader and compatible Metal-backed portability driver; a direct Metal backend
is future work. Static musl remains deliberately CPU-only rather than trying
to load proprietary glibc SDKs into a static executable. The CLI
`product` feature groups acquisition, serving, native control, MCP, TUI
and Web independently of models/backends. Both static musl distributions
enable it. Both built with no ELF interpreter or shared-library imports,
passed cache listing, offline acquisition preview, native daemon joined
shutdown and embedded MCP stdio (ARM64 under QEMU); actual x86-64 CPU GGUF
generation and HTTP chat completion with an existing authorized model also
passed. Original Qwen Safetensors CPU execution is not a supported CLI
route; Gemma 4 expansion remains last in the platform parity work.
Windows ARM64 intentionally excludes HIP/ROCm; no vendor support is
claimed there. Desktop release profiles now select standalone serving, reusing the same
Service owner and joined retirement path. Cold memory observation and
foreground cancellation have native Windows/macOS implementations. Both
macOS and both Windows release builds passed. The ARM64 Windows executable
statically links the LLVM-MinGW unwinder and uses the Windows system UCRT;
its PE imports no longer require a separate toolchain DLL. Both architectures
have passed [native Windows CI](#github-release-pipeline).
The Mac release profiles select acquisition. The shared cache,
acquisition, facade and CLI compile on Intel and ARM64 macOS; the artifact
unit-test harness links on both. Local APFS with enforced ownership and
no extended ACL is required for a writable Mac cache. Both case modes
are supported by exact directory-entry spelling checks, not Unicode
normalization or case folding of source identities. Local import remains
same-volume. The existing release startup validator checks actual local
cache publication and alias refusal on GNU/musl/Mac binaries. Linux
regressions and strict Clippy passed. Both refreshed optimized Mac
distributions and the x86-64 static musl build from 7318982e realized;
all three headers/checksums verified and the actual musl cache smoke passed.
macOS now selects the shared product profile. Native attachment uses the
same Unix HTTP/SSE owner and fixed grants as Linux, with descriptor-relative
socket operations, exact APFS name checks and peer UID authentication.
Native macOS CI exercises APFS and local transport. The Windows cache
SDK and CLI use the same canonical snapshot, pull and verified-source
owners. Cache storage requires a local NTFS volume with an allocation unit
of at most 4 KiB and an owner-private root. Let the store create the root;
it does not repair inherited ACLs. `model list` and other cold reads never
create it. `XDG_CACHE_HOME` takes precedence over the home fallback
(`USERPROFILE` when `HOME` is absent on Windows).

Both Windows releases enable the shared `product` profile, including
explicit pulls and authenticated native hosting. Windows by-name exchange,
local HF import and snapshot reclamation remain unsupported.
The SDK and daemon share the existing HTTP/SSE protocol over
local-only named pipes. The kernel checks the protected user-only DACL on
open; both sides inspect their held pipe handle. The daemon retains its
exclusive reservation through Service shutdown. No TCP or PID-based fallback.
The CLI product source build shares the same TUI, Web and MCP bootstrap
and fixed grants on all three platforms. On Windows, MCP uses redirected
byte pipes; conventional inherited synchronous handles do not require a
Tokio blocking stdin worker. The Windows runner checks the release binary,
NTFS publication/retained readers, native pipe authorization and foreground
process/attached UI lifetimes.
Cross-linking and Wine do not establish native filesystem qualification.

On an ordinary compatible GNU Linux build host:

```sh
./scripts/build-linux-release.sh dist
```

The portable musl and desktop cross-release set is defined in [nix/release.nix](../nix/release.nix)
and materialized by [build-release-artifacts.sh](../scripts/build-release-artifacts.sh):

```sh
nix build .#release-all
./scripts/build-release-artifacts.sh dist
```

The `-musl-vulkan` binaries use the target's standard `/lib/ld-musl-<arch>.so.1`,
not the Nix store. Install the architecture-matching musl runtime and libgcc.
Local Vulkan needs a **musl-built** Vulkan loader and compatible ICD; neither
is needed for CPU use. `doctor` reports loader availability; `device list`
reports hardware, not model eligibility. A software ICD is not a substitute
for a requested integrated or discrete GPU. To use a GNU CUDA/ROCm host, attach with
`zerogravity mcp --stdio --connect /path/to/control.sock` (or the attached UI).
The existing host keeps its grants, model, state and device allocations. No
GPU SDK or second libc crosses the socket.

The Nix-native package is a different artifact with a compatible runtime closure,
not a portable ELF copied from the Nix store. On NixOS use `nix run .#zerogravity`
or install the native package. A foreign GNU ELF may need a compatible ELF
interpreter (for example nix-ld) before its own discovery code can execute.

## GitHub release pipeline

[Build binaries](../.github/workflows/build-binaries.yml) runs on PRs, pushes
to `main`, manual dispatch and `v*` tag pushes. **Manual dispatch is a
rehearsal, even when a tag is selected.** No repository write access is
needed to build or validate.

1. Check the Nix flake (including Rust tests, lint, packages and module),
   and run native Windows and macOS source tests. A version tag must match
   `v` followed by `[workspace.package].version` in `Cargo.toml`.
2. Build the eight Nix cross targets on separate runners and both GNU
   targets natively on Debian 12. Test the actual executables on matching
   OS/architecture runners: version, architecture, compiled backends,
   startup and applicable product and installer checks. Dynamic musl runs
   on Alpine with software Vulkan. [Hosted run 48968949223](https://github.com/abird-ai/zerogravity/actions/runs/48968949223)
   passed these build and native gates before bundle assembly was added.
3. [Assemble](../scripts/assemble-release.py) the exact ten outputs from
   that run, checking each filename, sidecar and shared version. Download
   `zerogravity-binaries` from the run for 14 days (individual build
   artifacts: 7 days). It includes both installers, the project license,
   `VERSION`, `PLATFORMS.txt`, a commit/size/SHA-256 manifest, a CycloneDX
   source SBOM and `SHA256SUMS`. The SBOM covers Cargo and CLI web npm
   locks, including optional and development inputs; it does **not** list
   the exact linked libraries or host GPU stack for a given binary.
4. The publication job has no checkout or build step. It downloads the
   validated bundle by artifact ID, verifies checksums and the live ref
   against the manifest commit, and publishes individual assets. PRs and
   manual runs never publish. No existing release or dev tag is overwritten.

| Push | GitHub release | Installer channel |
| --- | --- | --- |
| `main` branch, still at the tested commit | `dev-<full commit SHA>`, prerelease, never Latest | `dev` (default) |
| Matching stable tag such as `v1.0.0` | Versioned release with generated notes | `main` (GitHub Latest) |
| Matching prerelease tag such as `v1.0.0-rc.1` | Prerelease, never Latest | Exact pin only |

The **branch** `main` feeds **channel** `dev`. A failed or superseded
build cannot replace a published dev build. Each dev release gets its own
commit-specific tag instead of a moving ref. `--version` reports the Cargo
package version, not the release channel. Use the printed dev tag and
`release-manifest.json` to identify or reproduce a particular build.

A dev release does not require a stable tag or version bump. Before a
versioned release, review the changes, version, licenses and green CI run.
Only with explicit authorization, create and push the matching signed tag
on the reviewed commit. The tag run builds and tests its own artifacts.
Check the [release page](https://github.com/abird-ai/zerogravity/releases)
and installers after publication. If an upload fails, inspect any draft
before retrying. These checks do not establish physical GPU execution,
platform signing or notarization.

To inspect a candidate without publishing, set `RUN_ID` to the successful
run ID and use a new directory. Artifact extraction drops executable bits:

```sh
gh run download "$RUN_ID" -R abird-ai/zerogravity -n zerogravity-binaries -D candidate
(cd candidate && sha256sum --check --strict SHA256SUMS)
```

## Release installers

See [Quick install](#quick-install) for the `dev` and `main` commands.
Both channels download published assets, never a private Actions artifact.

- **Pin:** use `sh ./install.sh <tag>` or `.\install.ps1 -Version <tag>`
  with a published version or `dev-<40 hex digits>`. Each release's notes
  include a command pinning both the script and binary. Dev discovery
  uses the public GitHub Releases API; pinning avoids that API request.
- **Environment:** `ZEROGRAVITY_CHANNEL=dev|main`. An explicit
  `ZEROGRAVITY_VERSION` overrides the channel (`latest` means stable).
  Use `ZEROGRAVITY_INSTALL_DIR` to change the destination and
  `ZEROGRAVITY_REPO` to select another trusted GitHub repository.
  An explicit base URL bypasses GitHub discovery.

Linux defaults to the GNU release. Set `ZEROGRAVITY_LINUX_ABI=musl` for
the static CPU-only asset or `ZEROGRAVITY_LINUX_ABI=musl-vulkan` for the
dynamic musl asset. An unavailable or unstartable requested asset is an
error; the installer never silently substitutes another variant.
For GPU execution on NixOS prefer the native Nix package and its
compatible runtime closure.

The base URL override is `ZEROGRAVITY_RELEASE_BASE_URL` or PowerShell
`-ReleaseBaseUrl`. A checksum fetched from the same release host detects
corruption; it does not authenticate against a compromised host. Dev tags
are created by CI, not signed version tags. Platform signing remains separate.
Run `./scripts/test-install.sh ./target/release/zerogravity` after building
the local executable for the offline installer fixture.

## NixOS service definition

The flake exports `nixosModules.default` and `nixosModules.zerogravity`. After
importing the module, keep its service disabled until serving is implemented:

```nix
services.zerogravity.enable = false;
```

The [module](../nix/module.nix) defines package, absolute workingDirectory,
extraArgs, non-secret environment and optional runtime environmentFile settings.
An enabled unit invokes `zerogravity serve`, which currently refuses as
unimplemented; `Restart = "no"` prevents a restart loop. The unit uses
DynamicUser, private temporary storage, state/cache directories, journal output,
a restricted umask and no automatic firewall exposure. It is a service
definition, not a working server. Keep secrets out of the Nix store and ordinary
environment attributes; a future serving change needs its own integration tests.
