#!/usr/bin/env bash
# Run on an ordinary glibc Linux build host (CI: Debian 12). No Nix SDK or
# GPU hardware is needed; native libraries are resolved by the runtime loader.
set -euo pipefail
repo="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output="${1:-dist}"
case "$output" in /*) ;; *) output="$PWD/$output" ;; esac
cd "$repo"
test "$(uname -s)" = Linux
case "$(uname -m)" in
  x86_64)
    arch=x86_64
    target=x86_64-unknown-linux-gnu
    interpreter=/lib64/ld-linux-x86-64.so.2
    features=(--features all)
    ;;
  aarch64)
    arch=aarch64
    target=aarch64-unknown-linux-gnu
    interpreter=/lib/ld-linux-aarch64.so.1
    # ARM64 production GPU routes have not yet been physically qualified.
    features=(--no-default-features --features "cpu,all-models,acquisition,serve,tui,web,mcp")
    ;;
  *) echo "Unsupported native Linux release architecture" >&2; exit 2 ;;
esac
test "$(getconf GNU_LIBC_VERSION | awk '{print $1}')" = glibc
# Match the supported cudarc binding set; runtime installation is independent.
export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-13040}"
cargo build --locked --release --target "$target" -p zerogravity-cli --bin zerogravity "${features[@]}"
binary="${CARGO_TARGET_DIR:-target}/$target/release/zerogravity"
readelf -l "$binary" | grep -F "[Requesting program interpreter: $interpreter]"
if readelf -d "$binary" | grep -Eq '\((RPATH|RUNPATH)\)|/nix/store/'; then
  echo "Distribution binary must not depend on build-local library paths" >&2
  exit 1
fi
# Debian 12 is our deliberate minimum GNU ABI, not the local compiler's ABI.
required="$(readelf --version-info "$binary" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | sed 's/GLIBC_//' | sort -Vu | tail -1)"
test -n "$required"
if [[ "$(printf '%s\n' "$required" 2.36 | sort -V | tail -1)" != 2.36 ]]; then
  echo "Binary requires glibc $required; baseline is 2.36" >&2
  exit 1
fi
# Optional GPU libraries must never become startup dependencies.
if readelf -d "$binary" | grep -Ei 'NEEDED.*(libcuda|libnvrtc|libcublas|libamdhip|libhiprtc|librocblas|libvulkan)'; then
  echo "A GPU dependency was linked instead of dynamically loaded" >&2
  exit 1
fi
# An SDK-free runner must be able to observe the CPU and inspect every
# compiled GPU backend even when the vendor runtime is not installed.
# Validate before materializing the distribution asset.
python3 -B scripts/check-cli-startup.py "$binary" \
  --arch "$arch" --workspace "$repo/Cargo.toml"
mkdir -p "$output"
asset="zerogravity-linux-$arch"
install -m 0755 "$binary" "$output/$asset"
(
  cd "$output"
  sha256sum "$asset" > "$asset.sha256"
)
printf '%s\n' "$asset: glibc >= $required; $target"
