# Development, builds and release definitions

Use [CONTRIBUTING.md](../CONTRIBUTING.md) for contribution and AI-assisted plan
authorship, [AGENTS.md](../AGENTS.md) for repository boundaries, and the
[plan index](../.agents/plans/TODO.md) for current implementation and test work.
The architecture is described in the [engineering specification](ENGINEERING_SPECIFICATION.md).
This guide describes the checked-in build interfaces; it does not certify every
platform, model or release target.

## Install the CLI

The first prebuilt binary release is pending. To install the portable CPU build
with the terminal and Web interfaces, use Git and the repository's Rust toolchain:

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
The [source filter](../nix/source.nix) and Git flake inputs determine the included
files; local untracked changes are not automatically part of a Git flake source.
Local Cargo success does not establish a Nix, cross-target or installed-service
pass.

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

Recovery checkpoint (2026-12-02): the package built from `d77d45d5`
(CUDA 12.9 / ROCm 7.2.3) passed the wrapper and direct-ELF runtime checks
on L5; `e2ee3a3f` adds the passing native-runtime and source-integrity
flake gates. The exact package ELF was transferred to X2 and verified by
SHA-256. With no SDK environment overrides, both ordinary source-numerical
(2 generated tokens) and native-numerical (4 generated tokens) Qwen3.5-0.8B
runs succeeded on PCI `0000:c6:00.0`, context 512, 9 prompt tokens.
Observed VRAM returned to within 172 KiB of the pre-run baseline.
The same verified ELF passed the corresponding `run-cuda` smoke on L5
(RTX 3060, PCI `0000:01:00.0`, 9 prompt tokens, 2 generated tokens,
context 512); NVML-reported usage returned to the exact 2131 MiB baseline.
These are bounded physical CUDA/ROCm results, not comprehensive numerical,
release-runner or full workspace-gate qualification.

Workspace recovery: the isolated assembled gate on `0fe7aa5e` passed
source/architecture, all GPU feature-boundary checks and the CPU workspace
batch. It completed 145 Rust suites (1632 passed, 0 failed, 70 ignored)
before Web-only strict Clippy refused the unused inference endpoint helper.
The corrected feature guard passed strict Clippy in Web-only, Web/native,
TUI-only and serving-only configurations. The new `source` and `sdk`
phases also completed; dispatch tests preserve the original Linux/macOS
command order and partial/failure semantics. Remaining gate phases:
`cache`, `references`, `cpu-product`, `serving`, `native-protocol`,
`native-ui`, `acquisition`, `portable-release`, and `tooling`.
Revalidate affected scopes after source changes. Debian GNU release builds
remain open; the local container image acquisition lacked a configured
trust policy, so no trust setting was weakened.

The newer host SDK closure is a separate installation and may require
a newer glibc than the running process provides.

## Linux GNU releases and optional CPU cross-releases

The primary Linux assets retain the installer-compatible names, but use the
native GNU ABI. CI builds them in Debian 12 (glibc 2.36), without vendor SDKs
or a GPU. The build helper checks the ELF interpreter, required glibc symbol
versions, absence of build-local RPATH/RUNPATH and absence of GPU DT_NEEDED
entries before accepting the artifact. The cold startup check additionally
verifies the workspace version, CPU inventory, expected compiled backends
and actionable runtime failures with a clean SDK environment. It runs
before the release asset and checksum are materialized.

| Asset | ABI / compiled scope |
| --- | --- |
| `zerogravity-linux-x86_64` | x86_64 GNU, full production features |
| `zerogravity-linux-aarch64` | ARM64 GNU, CPU production features |
| `zerogravity-linux-x86_64-musl` | x86_64 static musl, CPU text only |
| `zerogravity-linux-aarch64-musl` | ARM64 static musl, CPU text only |
| `zerogravity-windows-x86_64.exe` | x86_64 MinGW, CPU text only |
| `zerogravity-windows-aarch64.exe` | ARM64 LLVM-MinGW, CPU text only |
| `zerogravity-macos-x86_64` | x86_64 Apple, unsigned CPU text |
| `zerogravity-macos-aarch64` | ARM64 Apple, unsigned CPU text |

On an ordinary compatible GNU Linux build host:

```sh
./scripts/build-linux-release.sh dist
```

The optional CPU cross-release set is defined in [nix/release.nix](../nix/release.nix)
and materialized by [build-release-artifacts.sh](../scripts/build-release-artifacts.sh):

```sh
nix build .#release-all
./scripts/build-release-artifacts.sh dist
```

The Nix-native package is a different artifact with a compatible runtime closure,
not a portable ELF copied from the Nix store. On NixOS use `nix run .#zerogravity`
or install the native package. A foreign GNU ELF may need a compatible ELF
interpreter (for example nix-ld) before its own discovery code can execute.
CI combines the GNU Linux builds and portable cross builds only after their
individual gates, checks SHA-256 sidecars, and publishes only matching version
tags without overwriting an existing release. Compilation and startup checks
do not qualify physical GPU execution or platform signing.

## Release installers

[install.sh](../install.sh) and [install.ps1](../install.ps1) select an OS/CPU
asset, verify its SHA-256 and reported binary version, and replace the executable
under a user-selected directory. They install no service. They require an
explicit release repository or base URL; no remote repository is guessed.
For an authorized, existing release:

```sh
ZEROGRAVITY_REPO=OWNER/zerogravity ZEROGRAVITY_VERSION=0.1.0 \
  ZEROGRAVITY_INSTALL_DIR="$HOME/.local/bin" ./install.sh
```

```powershell
.\install.ps1 -Repository "OWNER/zerogravity" -Version "0.1.0"
```

Linux defaults to the GNU release. To explicitly install the portable
CPU-only musl artifact instead, use `ZEROGRAVITY_LINUX_ABI=musl` with
the POSIX installer. An unavailable or unstartable GNU artifact is an
error; the installer never silently substitutes a CPU-only binary.
For GPU execution on NixOS prefer the native Nix package and its
compatible runtime closure.

The base URL override is `ZEROGRAVITY_RELEASE_BASE_URL` or PowerShell
`-ReleaseBaseUrl`. A checksum fetched from the same release host detects
corruption; it does not authenticate against a compromised host. Release signing
and Windows/macOS signing remain separately governed work. The offline installer
fixture is `./scripts/test-install.sh ./target/release/zerogravity` after building
the local executable.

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
