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

scratch_base="$(cd -- "${TMPDIR:-/tmp}" && pwd -P)"
scratch="$(mktemp -d "$scratch_base/zg-test-install.XXXXXX")"
cleanup() {
  case "$scratch" in
    "$scratch_base"/zg-test-install.??????) rm -rf -- "$scratch" ;;
  esac
}
trap cleanup EXIT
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
  ZEROGRAVITY_LINUX_ABI="${1:-gnu}" \
    ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
    ZEROGRAVITY_INSTALL_DIR="${2:-$scratch/install}" \
    "$repo/install.sh"
}

env -u ZEROGRAVITY_LINUX_ABI \
  ZEROGRAVITY_RELEASE_BASE_URL="file://$scratch/releases" \
  ZEROGRAVITY_INSTALL_DIR="$scratch/install" "$repo/install.sh"
[[ -x "$scratch/install/zerogravity" ]]
[[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]
[[ "$("$scratch/install/zerogravity" --version)" == "$("$bin" --version)" ]]

# Exercise the piped entry point without GitHub or a JSON tool on the client.
mkdir "$scratch/mock"
cat > "$scratch/mock/curl" <<'SH'
#!/bin/sh
set -eu
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) shift; out=$1 ;;
    https://*) url=$1 ;;
  esac
  shift
done
releases=https://github.com/abird-ai/zerogravity/releases
case "$url" in
  https://api.github.com/repos/abird-ai/zerogravity/releases)
    printf '[{"tag_name":"v1.0.0"},{"tag_name":"%s"}]\n' "$DEV_TAG" > "$out" ;;
  https://api.github.com/repos/abird-ai/zerogravity/commits/1234abcd)
    printf '%s' "${DEV_TAG#dev-}" ;;
  "$releases/latest/download/VERSION")
    printf '%s\n' "$PACKAGE_VERSION" > "$out" ;;
  "$releases/download/$DEV_TAG/release-manifest.json"|"$releases/download/v$PACKAGE_VERSION/release-manifest.json")
    if [ "$url" = "$releases/download/$DEV_TAG/release-manifest.json" ]; then
      printf '%s' "${DEV_STATUS:-200}"
      [ "${DEV_STATUS:-200}" = 200 ] || exit 0
    fi
    printf '{"git_commit":"%s","version":"%s"}\n' "${PUBLISHED:-${DEV_TAG#dev-}}" "$PACKAGE_VERSION" > "$out" ;;
  "https://raw.githubusercontent.com/abird-ai/zerogravity/${DEV_TAG#dev-}/Cargo.toml")
    printf '[workspace.package]\nversion = "%s"\n' "$PACKAGE_VERSION" > "$out" ;;
  "$releases/download/$EXPECTED_TAG/"*)
    case "${url##*/}" in
      VERSION) printf '%s\n' "$PACKAGE_VERSION" > "$out" ;;
      *) cp "$ASSET_ROOT/${url##*/}" "$out" ;;
    esac ;;
  *) echo "Unexpected download: $url" >&2; exit 1 ;;
esac
SH
chmod +x "$scratch/mock/curl"
(
  unset ZEROGRAVITY_REPO ZEROGRAVITY_RELEASE_BASE_URL ZEROGRAVITY_CHANNEL ZEROGRAVITY_VERSION ZEROGRAVITY_LINUX_ABI
  export PATH="$scratch/mock:$PATH" ASSET_ROOT="$scratch/releases" ZEROGRAVITY_INSTALL_DIR="$scratch/channel"
  export DEV_TAG=dev-1234abcd90123456789012345678901234567890
  version="$("$bin" --version)"
  export PACKAGE_VERSION="${version#zerogravity v}"
  EXPECTED_TAG="$DEV_TAG" sh -s < "$repo/install.sh"
  cmp "$bin" "$scratch/channel/zerogravity"
  EXPECTED_TAG="v$PACKAGE_VERSION" sh -s -- main < "$repo/install.sh"
  EXPECTED_TAG="v$PACKAGE_VERSION" sh -s -- "v$PACKAGE_VERSION" < "$repo/install.sh"
  EXPECTED_TAG="$DEV_TAG" sh -s -- 1234ABCD < "$repo/install.sh"
  DEV_STATUS=404 EXPECTED_TAG="v$PACKAGE_VERSION" sh -s -- "${DEV_TAG#dev-}" < "$repo/install.sh"
  if DEV_STATUS=404 PUBLISHED=deadbeef90123456789012345678901234567890 EXPECTED_TAG="v$PACKAGE_VERSION" \
      sh -s -- 1234abcd < "$repo/install.sh" 2> "$scratch/mismatch"; then
    echo 'A release with the right version but wrong commit was accepted' >&2
    exit 1
  fi
  grep -Fq 'no matching release' "$scratch/mismatch"
  if DEV_TAG=no-dev EXPECTED_TAG="v$PACKAGE_VERSION" sh -s < "$repo/install.sh"; then
    echo "Missing dev release silently selected another build" >&2
    exit 1
  fi
)

# Hex case and CRLF do not change the checksum.
printf '%s  %s\r\n' "$(printf %s "$expected" | tr 'a-f' 'A-F')" "$asset" > "$scratch/releases/$asset.sha256"
installed="$scratch/install/zerogravity"
ln "$installed" "$scratch/first-install"
install_binary
[[ "$installed" -ef "$scratch/first-install" ]]

# Identical bytes with lost execute permission are not a usable installation.
chmod 0644 "$installed"
install_binary
[[ -x "$installed" && "$(hash_file "$installed")" == "$expected" ]]

# A matching digest alone must not authorize a different name or extra record.
for record in "$expected" "$expected  ${asset/zerogravity/ZeroGravity}" \
              "$expected  $asset extra" "$expected  $asset"$'\n'"$expected  $asset"; do
  printf '%s\n' "$record" > "$scratch/releases/$asset.sha256"
  if failure="$(install_binary 2>&1)"; then
    echo "installer fixture: malformed sidecar was accepted: $record" >&2
    exit 1
  fi
  grep -Fq 'invalid checksum sidecar' <<<"$failure"
done

# A checksum mismatch must be rejected without changing the installation.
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

# One executable exercises installer transport, not ABI qualification.
if [[ "$(uname -s)" == Linux ]]; then
  for abi in musl musl-vulkan; do
    if install_binary "$abi" >/dev/null 2>&1; then
      echo "installer fixture: missing $abi asset was silently substituted" >&2
      exit 1
    fi
    [[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]
    cp "$bin" "$scratch/releases/$asset-$abi"
    printf '%s  %s\n' "$expected" "$asset-$abi" > "$scratch/releases/$asset-$abi.sha256"
    install_binary "$abi" "$scratch/$abi"
    [[ "$(hash_file "$scratch/$abi/zerogravity")" == "$expected" ]]
  done
  if install_binary invalid "$scratch/invalid" >/dev/null 2>&1; then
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

  # A checksummed but unstartable dynamic asset must not trigger fallback.
  for abi in gnu musl-vulkan; do
    case "$abi" in
      gnu) broken="$asset"; diagnostic='ZEROGRAVITY_LINUX_ABI=musl' ;;
      musl-vulkan) broken="$asset-$abi"; diagnostic='native musl interpreter' ;;
    esac
    rm -f "$scratch/releases/$broken"
    printf '#!/bin/sh\nexit 1\n' > "$scratch/releases/$broken"
    printf '%s  %s\n' "$(hash_file "$scratch/releases/$broken")" "$broken" > "$scratch/releases/$broken.sha256"
    if failure="$(install_binary "$abi" 2>&1)"; then
      echo "installer fixture: unstartable $abi asset was accepted" >&2
      exit 1
    fi
    grep -Fq "$diagnostic" <<<"$failure"
    [[ "$(hash_file "$scratch/install/zerogravity")" == "$expected" ]]
  done
fi

# Probe stdout and exit status independently using a small checksummed asset.
cat > "$scratch/releases/$asset" <<'SH'
#!/bin/sh
printf '%b' "$ZG_TEST_IDENTITY"
exit "$ZG_TEST_EXIT"
SH
printf '%s  %s\n' "$(hash_file "$scratch/releases/$asset")" "$asset" > "$scratch/releases/$asset.sha256"
probe() {
  ZG_TEST_IDENTITY="$1" ZG_TEST_EXIT="${2:-0}" install_binary gnu "${3:-$scratch/install}"
}

ln "$installed" "$scratch/previous"
for identity in '' 'other v1\n' 'zerogravity v\n' 'zerogravity v \n' \
                'zerogravity v1\nextra\n' 'zerogravity v1\n\n' 'zerogravity v1\000x\n'; do
  if failure="$(probe "$identity" 2>&1)"; then
    echo "installer fixture: malformed identity accepted: $identity" >&2
    exit 1
  fi
  grep -Fq 'unexpected version string' <<<"$failure"
done
if probe 'zerogravity v1\n' 7 >/dev/null 2>&1; then
  echo 'installer fixture: version probe exit status ignored' >&2
  exit 1
fi
[[ "$installed" -ef "$scratch/previous" && -x "$installed" && "$(hash_file "$installed")" == "$expected" ]]

mkdir -p "$scratch/blocked/zerogravity" "$scratch/linked"
ln -s "$scratch/blocked/zerogravity" "$scratch/linked/zerogravity"
for dir in "$scratch/blocked" "$scratch/linked"; do
  if failure="$(probe 'zerogravity v1\n' 0 "$dir" 2>&1)"; then
    echo 'installer fixture: directory destination accepted' >&2
    exit 1
  fi
  grep -Fq 'destination is a directory' <<<"$failure"
done
[[ -L "$scratch/linked/zerogravity" && -d "$scratch/blocked/zerogravity" ]]
[[ -z "$(ls -A "$scratch/blocked/zerogravity")" ]]

# No semver parser: keep the reported label and accept an ordinary CRLF or EOF.
for ending in '\r\n' ''; do
  ZEROGRAVITY_VERSION=1-rc+build probe "zerogravity v1-rc+build$ending" 0 "$scratch/valid"
done

echo "POSIX installer fixture passed (install, executable repair, destination, checksum, version, explicit Linux ABI)."
