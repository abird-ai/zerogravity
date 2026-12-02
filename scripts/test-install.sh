#!/usr/bin/env bash
set -euo pipefail

# Purely local package-integrity regression test.
# Usage: scripts/test-install.sh [path-to-zerogravity-binary]
repo="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
bin="${1:-$repo/target/release/zerogravity}"
[[ -f "$bin" ]] || { echo "installer fixture: no binary at $bin" >&2; exit 1; }
bin="$(realpath "$bin")"

case "$(uname -s):$(uname -m)" in
  Linux:x86_64|Linux:amd64) asset=zerogravity-linux-x86_64 ;;
  Linux:aarch64|Linux:arm64) asset=zerogravity-linux-aarch64 ;;
  Darwin:x86_64) asset=zerogravity-macos-x86_64 ;;
  Darwin:arm64) asset=zerogravity-macos-aarch64 ;;
  *) echo "installer fixture not supported for this machine; use an eligible native runner" >&2; exit 1 ;;
esac

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/releases" "$scratch/install"
cp "$bin" "$scratch/releases/$asset"

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

expected="$(hash_file "$scratch/releases/$asset")"
printf '%s  %s\n' "$expected" "$asset" > "$scratch/releases/$asset.sha256"

install_binary() {
  ZEROGRAVITY_LINUX_ABI=gnu \
    ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
    ZEROGRAVITY_INSTALL_DIR="$scratch/install" \
    "$repo/install.sh"
}

env -u ZEROGRAVITY_LINUX_ABI \
  ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
  ZEROGRAVITY_INSTALL_DIR="$scratch/install" "$repo/install.sh"
[[ -x "$scratch/install/zerogravity" ]]
[[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]
[[ "$("$scratch/install/zerogravity" --version)" == "$("$bin" --version)" ]]

# The second run must be idempotent.
install_binary
[[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]

# An attacker-corrupted checksum must be rejected without changing the installation.
printf '%064d  %s\n' 0 "$asset" > "$scratch/releases/$asset.sha256"
if install_binary >/dev/null 2>&1; then
  echo "installer fixture: corrupt checksum was wrongly accepted" >&2
  exit 1
fi
[[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]

# An incorrect requested version must be rejected before replacement.
printf '%s  %s\n' "$expected" "$asset" > "$scratch/releases/$asset.sha256"
if ZEROGRAVITY_VERSION=999.0.0 install_binary >/dev/null 2>&1; then
  echo "installer fixture: mismatched requested version was wrongly accepted" >&2
  exit 1
fi
[[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]

# Linux GNU remains the default; CPU-only musl is an explicit asset choice.
# Use the same executable as a transport fixture, not as ABI qualification.
if [[ "$(uname -s)" == Linux ]]; then
  cp "$bin" "$scratch/releases/$asset-musl"
  printf '%s  %s\n' "$expected" "$asset-musl" > "$scratch/releases/$asset-musl.sha256"
  ZEROGRAVITY_LINUX_ABI=musl \
    ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
    ZEROGRAVITY_INSTALL_DIR="$scratch/musl" \
    "$repo/install.sh"
  [[ "$(hash_file "$scratch/musl/zerogravity")" == "$expected" ]]
  if ZEROGRAVITY_LINUX_ABI=invalid \
    ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
    ZEROGRAVITY_INSTALL_DIR="$scratch/invalid" \
    "$repo/install.sh" >/dev/null 2>&1; then
    echo "installer fixture: invalid Linux ABI was wrongly accepted" >&2
    exit 1
  fi
  [[ ! -e "$scratch/invalid" ]]
  # Even when the portable asset exists, a missing GNU asset must not
  # silently replace a GPU-capable installation with a CPU-only build.
  mv "$scratch/releases/$asset" "$scratch/releases/$asset.unavailable"
  if install_binary >/dev/null 2>&1; then
    echo "installer fixture: missing GNU asset was silently substituted" >&2
    exit 1
  fi
  [[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]

  # A correctly checksummed but unstartable GNU asset must also preserve
  # the installation and explain the explicit portable alternative.
  printf '#!/bin/sh\nexit 1\n' > "$scratch/releases/$asset"
  printf '%s  %s\n' "$(hash_file "$scratch/releases/$asset")" "$asset" > "$scratch/releases/$asset.sha256"
  if failure="$(install_binary 2>&1)"; then
    echo "installer fixture: unstartable GNU asset was accepted" >&2
    exit 1
  fi
  grep -Fq 'ZEROGRAVITY_LINUX_ABI=musl' <<<"$failure"
  [[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]
fi

echo "POSIX installer fixture passed (install, idempotency, checksum, version, explicit Linux ABI)."
