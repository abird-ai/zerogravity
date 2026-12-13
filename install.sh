#!/bin/sh
set -eu

die() {
  printf 'zerogravity installer: %s\n' "$*" >&2
  exit 1
}

hash_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    die 'sha256sum or shasum is required'
  fi
}

parse_version() {
  ending='\n'
  IFS= read -r line < "$1" || ending=''
  # read may discard NULs; compare the whole record, including any extra lines.
  printf '%s%b' "$line" "$ending" | cmp -s - "$1" || return 1
  if [ -n "$ending" ]; then line=${line%"$(printf '\r')"}; fi
  case "$line" in
    'zerogravity v'*) version=${line#'zerogravity v'} ;;
    *) return 1 ;;
  esac
  case "$version" in
    ''|' '*|*' '|*[[:cntrl:]]*) return 1 ;;
  esac
  printf '%s\n' "$version"
}

download() {
  curl -q --silent --show-error --location --proto-redir '=https' "$@"
}

fetch() {
  download --fail "$1" --output "$2"
}

full_sha() {
  [ "${#1}" -eq 40 ] || return 1
  case "$1" in *[!0-9a-f]*) return 1 ;; esac
}

valid_dev_tag() {
  case "$1" in dev-*) full_sha "${1#dev-}" ;; *) return 1 ;; esac
}

valid_version() {
  case "$1" in ''|[!0-9]*|*[!0-9a-zA-Z.+-]*) return 1 ;; esac
}

is_commit() {
  case "$1" in *[!0-9a-fA-F]*) return 1 ;; esac
  [ "${#1}" -ge 7 ] && [ "${#1}" -le 40 ]
}

# A version tag may be the only release for a commit. The workspace version
# locates a candidate; only the published manifest can confirm its identity.
select_commit() {
  commit=$(printf '%s' "$selection" | tr 'A-F' 'a-f')
  manifest="$workdir/manifest"
  if [ -n "$BASE_URL" ]; then
    fetch "${BASE_URL%/}/release-manifest.json" "$manifest"
  else
    if [ "${#commit}" -lt 40 ]; then
      resolved=$(download --fail -H 'Accept: application/vnd.github.sha' \
        "https://api.github.com/repos/$REPO/commits/$commit") || die "unknown or ambiguous commit: $commit"
      case "$resolved" in "$commit"*) ;; *) die "commit does not match $commit" ;; esac
      full_sha "$resolved" || die 'invalid commit response'
      commit=$resolved
    fi
    selection="dev-$commit"
    BASE_URL="$releases/download/$selection"
    status=$(download --write-out '%{http_code}' --output "$manifest" "$BASE_URL/release-manifest.json")
    case "$status" in
      200) ;;
      404)
        fetch "https://raw.githubusercontent.com/$REPO/$commit/Cargo.toml" "$workdir/project" || die "no release for $commit"
        version=$(awk -F '"' '/^\[/ { pkg = ($0 == "[workspace.package]") } pkg && /^version *=/ { print $2 }' "$workdir/project")
        valid_version "$version" || die "no release version for $commit"
        selection="v$version"
        BASE_URL="$releases/download/$selection"
        fetch "$BASE_URL/release-manifest.json" "$manifest" || die "no release for $commit" ;;
      *) die "release lookup failed for $commit (HTTP $status)" ;;
    esac
  fi
  published=$(sed -n 's/.*"git_commit"[[:space:]]*:[[:space:]]*"\([0-9a-f]*\)".*/\1/p' "$manifest")
  full_sha "$published" || die 'invalid release commit'
  case "$published" in "$commit"*) ;; *) die "no matching release for $commit" ;; esac
  requested=$(sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$manifest")
  valid_version "$requested" || die 'invalid release version'
  case "$selection" in v*) [ "$selection" = "v$requested" ] || die 'release version mismatch' ;; esac
}

# Parse the complete installer before doing any work when piped into sh.
{
  [ "$#" -le 1 ] || die 'usage: install.sh [dev|main|VERSION|COMMIT]'
  channel="${ZEROGRAVITY_CHANNEL:-dev}"
  case "$channel" in dev|main) ;; *) die 'ZEROGRAVITY_CHANNEL must be dev or main' ;; esac
  selection="${1:-${ZEROGRAVITY_VERSION:-$channel}}"
  REPO="${ZEROGRAVITY_REPO:-abird-ai/zerogravity}"
  BASE_URL="${ZEROGRAVITY_RELEASE_BASE_URL:-}"
  [ -n "${ZEROGRAVITY_INSTALL_DIR:-${HOME:-}}" ] || die 'set HOME or ZEROGRAVITY_INSTALL_DIR'
  INSTALL_DIR="${ZEROGRAVITY_INSTALL_DIR:-$HOME/.local/bin}"

  case "$(uname -s)" in
    Linux)
      case "$(uname -m)" in
        x86_64|amd64) ASSET='zerogravity-linux-x86_64' ;;
        aarch64|arm64) ASSET='zerogravity-linux-aarch64' ;;
        *) die "unsupported Linux architecture: $(uname -m)" ;;
      esac
      case "${ZEROGRAVITY_LINUX_ABI:-gnu}" in
        gnu) ;;
        musl|musl-vulkan) ASSET="$ASSET-$ZEROGRAVITY_LINUX_ABI" ;;
        *) die 'ZEROGRAVITY_LINUX_ABI must be gnu, musl, or musl-vulkan' ;;
      esac
      ;;
    Darwin)
      case "$(uname -m)" in
        x86_64|amd64) ASSET='zerogravity-macos-x86_64' ;;
        arm64|aarch64) ASSET='zerogravity-macos-aarch64' ;;
        *) die "unsupported macOS architecture: $(uname -m)" ;;
      esac
      ;;
    MINGW*|MSYS*|CYGWIN*)
      case "$(uname -m)" in
        x86_64|amd64) ASSET='zerogravity-windows-x86_64.exe' ;;
        arm64|aarch64) ASSET='zerogravity-windows-aarch64.exe' ;;
        *) die "unsupported Windows architecture: $(uname -m)" ;;
      esac
      ;;
    *) die "unsupported OS: $(uname -s)" ;;
  esac

  command -v curl >/dev/null 2>&1 || die 'curl is required'
  workdir="$(mktemp -d "${TMPDIR:-/tmp}/zerogravity-install.XXXXXX")"
  stage=''
  cleanup() {
    if [ -n "$stage" ]; then
      rm -f -- "$stage/$binary"
      rmdir -- "$stage"
    fi
    rm -f -- "$workdir/$ASSET" "$workdir/$ASSET.sha256" "$workdir/version" "$workdir/releases" \
      "$workdir/manifest" "$workdir/project"
    rmdir -- "$workdir"
  }
  trap cleanup 0
  trap 'exit 1' HUP INT TERM

  requested=''
  releases="https://github.com/$REPO/releases"
  if is_commit "$selection"; then
    select_commit
  else
    case "$selection" in
      dev|main|latest) ;;
      dev-*) valid_dev_tag "$selection" || die 'expected dev- followed by a full commit SHA' ;;
      *) requested=${selection#v}; valid_version "$requested" || die 'expected dev, main, a release version or a commit' ;;
    esac
  fi

  if [ -z "$BASE_URL" ]; then
    case "$selection" in
      dev)
        # Published releases only, newest first. Never install a branch build or a draft.
        fetch "https://api.github.com/repos/$REPO/releases" "$workdir/releases"
        selection=$(LC_ALL=C awk '
          match($0, /"tag_name"[[:space:]]*:[[:space:]]*"dev-[0-9a-f]+"/) {
            tag = substr($0, RSTART, RLENGTH)
            split(tag, fields, "\"")
            if (length(fields[4]) == 44) { print fields[4]; exit }
          }
        ' "$workdir/releases")
        valid_dev_tag "$selection" || die 'no published dev build found'
        ;;
      main|latest)
        fetch "$releases/latest/download/VERSION" "$workdir/version" || die 'stable release unavailable; try the dev channel'
        requested=$(cat "$workdir/version")
        valid_version "$requested" || die 'invalid stable release version'
        ;;
    esac
    if [ -n "$requested" ]; then
      selection="v$requested"
    fi
    BASE_URL="$releases/download/$selection"
    case "$selection" in
      dev-*)
        fetch "$BASE_URL/VERSION" "$workdir/version"
        requested=$(cat "$workdir/version")
        valid_version "$requested" || die 'invalid dev build version'
        ;;
    esac
  fi

  printf 'Downloading %s (%s)...\n' "$ASSET" "$selection"
  fetch "${BASE_URL%/}/$ASSET" "$workdir/$ASSET"
  fetch "${BASE_URL%/}/$ASSET.sha256" "$workdir/$ASSET.sha256"

  expected="$(LC_ALL=C awk -v asset="$ASSET" '
    NR == 1 {
      sub(/\r$/, "")
      if (NF == 2 && $2 == asset && length($1) == 64 && $1 ~ /^[0-9a-fA-F]+$/)
        digest = tolower($1)
    }
    END { if (NR != 1 || length(digest) != 64) exit 1; print digest }
  ' "$workdir/$ASSET.sha256")" || die 'invalid checksum sidecar'
  actual="$(hash_file "$workdir/$ASSET" | tr 'A-F' 'a-f')"
  [ "$actual" = "$expected" ] || die 'SHA-256 mismatch, refusing to install'

  chmod 0755 "$workdir/$ASSET"
  if ! "$workdir/$ASSET" --version > "$workdir/version"; then
    case "$ASSET" in
      zerogravity-linux-x86_64|zerogravity-linux-aarch64)
        die 'GNU binary cannot start; use the native Nix package on NixOS, or explicitly select ZEROGRAVITY_LINUX_ABI=musl for the portable CPU-only build'
        ;;
      *-musl-vulkan)
        die 'dynamic musl binary cannot start; check the native musl interpreter and libgcc_s.so.1 (Vulkan also needs a compatible loader and driver)'
        ;;
      *) die 'downloaded asset fails --version' ;;
    esac
  fi
  reported_version="$(LC_ALL=C parse_version "$workdir/version")" || die 'downloaded asset reports an unexpected version string'

  if [ -n "$requested" ]; then
    [ "$reported_version" = "$requested" ] || die 'downloaded binary version differs from requested version'
  fi

  mkdir -p "$INSTALL_DIR"
  case "$ASSET" in *.exe) binary='zerogravity.exe' ;; *) binary='zerogravity' ;; esac
  destination="$INSTALL_DIR/$binary"

  [ ! -d "$destination" ] || die "install destination is a directory: $destination"
  if [ -f "$destination" ] && [ -x "$destination" ] && [ "$(hash_file "$destination" | tr 'A-F' 'a-f')" = "$expected" ]; then
    printf 'zerogravity v%s is already installed at %s\n' "$reported_version" "$destination"
    exit 0
  fi

  # Target the parent with the final basename; never move inside a destination directory.
  stage="$(mktemp -d "$INSTALL_DIR/.$binary.XXXXXX")"
  cp "$workdir/$ASSET" "$stage/$binary"
  chmod 0755 "$stage/$binary"
  mv -f "$stage/$binary" "$INSTALL_DIR/"

  printf 'Installed zerogravity v%s at %s\n' "$reported_version" "$destination"
  case ":${PATH:-}:" in
    *":$INSTALL_DIR:"*) ;;
    *) printf 'Add %s to PATH to use zerogravity.\n' "$INSTALL_DIR" ;;
  esac
} </dev/null
