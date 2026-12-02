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

## Linux GNU releases and optional CPU cross-releases

The primary Linux assets retain the installer-compatible names, but use the
native GNU ABI. CI builds them in Debian 12 (glibc 2.36), without vendor SDKs
or a GPU. The build helper checks the ELF interpreter, required glibc symbol
versions, absence of build-local RPATH/RUNPATH and absence of GPU DT_NEEDED
entries before accepting the artifact.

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
