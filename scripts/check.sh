#!/usr/bin/env bash
set -euo pipefail

repo="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

# A selected phase is an explicit partial gate; no options runs the entire gate.
phases=(source gpu cpu sdk cache references cpu-product serving native-protocol native-ui acquisition portable-release tooling)
usage() {
  printf 'Usage: %s [--phase NAME ... | --list-phases]
' "$0"
  printf 'Without --phase, run every applicable phase in order.
'
}
linux_only() {
  case "$1" in references|cpu-product|serving|native-protocol|native-ui|acquisition) return 0 ;; *) return 1 ;; esac
}
known_phase() {
  local name
  for name in "${phases[@]}"; do [[ "$name" != "$1" ]] || return 0; done
  return 1
}
selected=()
while (($#)); do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --list-phases)
      for phase in "${phases[@]}"; do
        if linux_only "$phase"; then printf '%s (Linux)\n' "$phase"; else printf '%s\n' "$phase"; fi
      done
      exit 0 ;;
    --phase)
      if (($# < 2)) || ! known_phase "$2"; then
        printf 'Unknown or missing validation phase: %s\n' "${2:-<missing>}" >&2
        usage >&2; exit 2
      fi
      selected+=("$2"); shift 2 ;;
    *) usage >&2; exit 2 ;;
  esac
done
full=true
if ((${#selected[@]})); then full=false; else selected=("${phases[@]}"); fi
is_linux=false
if [[ "$(uname -s)" == Linux ]]; then is_linux=true; fi
if ! "$full" && ! "$is_linux"; then
  for phase in "${selected[@]}"; do
    if linux_only "$phase"; then printf 'Phase %s requires Linux.\n' "$phase" >&2; exit 2; fi
  done
fi
want_phase() {
  local name
  for name in "${selected[@]}"; do [[ "$name" != "$1" ]] || return 0; done
  return 1
}

command -v python3 >/dev/null 2>&1 || { echo "Python 3 is required for workspace and qualification checks." >&2; exit 1; }

if [[ "$(uname -s)" == Linux && "${ZG_NATIVE_GPU_ISOLATION:-}" == bubblewrap-seccomp ]]; then
  echo "scripts/check.sh requires a private loopback-capable network namespace; rerun native-gpu.py with --require-private-network or use a connector with an isolated network namespace." >&2
  exit 1
fi

loopback_ready=false
ensure_loopback() {
  if "$loopback_ready"; then return; fi
  # The standalone serving crate has loopback tests in the CPU package set.
  if [[ "$(uname -s)" == Linux ]]; then
    # In namespace isolation modes native-gpu.py provides a private network
    # namespace with lo down. Enable only that namespace's loopback; never change
    # a host interface or route.
    python3 - <<'PYLOOPBACK'
import fcntl
import os
import socket
import struct
from pathlib import Path

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as control:
    request = struct.pack("16sH22x", b"lo", 0)
    current = fcntl.ioctl(control, 0x8913, request)
    flags = struct.unpack_from("H", current, 16)[0]
    if not flags & 1:
        mapping = Path("/proc/self/uid_map").read_text().split()
        if len(mapping) != 3 or mapping[0] != "0" or mapping[1] == "0" or mapping[2] != "1":
            raise SystemExit("refusing to change loopback outside a private mapped user namespace")
        # NS_GET_USERNS returns the network namespace's owning user namespace.
        # Unlike /proc/1/ns, these own-process handles work with restricted proc.
        network = os.open("/proc/self/ns/net", os.O_RDONLY)
        try:
            owner = fcntl.ioctl(network, 0xB701)
            try:
                if os.fstat(owner).st_ino != os.stat("/proc/self/ns/user").st_ino:
                    raise SystemExit("refusing to change a network namespace owned by another user namespace")
            finally:
                os.close(owner)
        finally:
            os.close(network)
        fcntl.ioctl(control, 0x8914, struct.pack("16sH22x", b"lo", flags | 1))
PYLOOPBACK
  fi
  loopback_ready=true
}

check_source() {
  echo "Checking Rust formatting..."
  cargo fmt --all -- --check

  echo "Checking architecture boundaries and production dependency graph..."
  python3 -B scripts/check-architecture.py
  python3 -B scripts/test-check-architecture.py
  python3 -B scripts/test-check-phases.py
}

check_gpu() {
  bash scripts/check-gpu-feature-boundaries.sh
}

check_cpu() {
  # Explicit CPU owners keep optional GPU compilers and qualification tools out
  # of default CI. Cargo's --all-features would also enable diagnostic GPU paths.
  cpu_packages=(
    -p zerogravity-platform -p zerogravity-core -p zerogravity-artifacts -p zerogravity-cpu
    -p zerogravity-model-qwen35 -p zerogravity-model-gemma4 -p zerogravity-model-bert
    -p zerogravity-engine -p zerogravity-serving -p zerogravity -p zerogravity-cli
  )
  cpu_features='zerogravity/mcp-http,zerogravity-cli/cpu,zerogravity-cli/model-qwen35,zerogravity-cli/text,zerogravity-cli/tui,zerogravity-cli/web,zerogravity-cli/diagnostic-cpu-checkpoint,zerogravity/state-checkpoint,zerogravity-cli/diagnostic-gdn-trace,zerogravity-model-qwen35/source-binding,zerogravity/model-gemma4-text-reference,zerogravity-model-gemma4/text-tokenizer,zerogravity-model-gemma4/audio-reference,zerogravity-model-bert/source-binding,zerogravity/model-bert-cpu-candidate,zerogravity/model-gemma4-audio-candidate,zerogravity-cli/gemma4-cpu-candidate'
  if [[ "$(uname -s)" == Linux ]]; then
    cpu_features+=",zerogravity/native,zerogravity-cli/mcp"
  fi
  cpu_args=(--locked --offline --no-default-features "${cpu_packages[@]}" --features "$cpu_features")

  echo "Checking workspace owners and explicit CPU dependency isolation..."
  python3 - <<'PYWORKSPACE'
import json, subprocess
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--locked", "--offline", "--no-deps", "--format-version", "1"
]))
names = {p["id"]: p["name"] for p in metadata["packages"]}
expected = {"zerogravity-platform", "zerogravity-core", "zerogravity-artifacts", "zerogravity-cpu", "zerogravity-model-qwen35", "zerogravity-model-gemma4", "zerogravity-model-bert", "zerogravity", "zerogravity-cli", "zerogravity-gpu", "zerogravity-gpu-qualify", "zerogravity-engine", "zerogravity-serving"}
assert {names[m] for m in metadata["workspace_members"]} == expected
assert {names[m] for m in metadata["workspace_default_members"]} == {"zerogravity", "zerogravity-cli"}
for selected in ["cpu,model-qwen35,text", "cpu,model-qwen35,text,cache"]:
    tree = subprocess.check_output([
        "cargo", "tree", "--locked", "--offline", "-p", "zerogravity-cli", "--no-default-features",
        "--features", selected, "--edges", "normal,build", "--prefix", "none", "--format", "{p}"
    ], text=True)
    for line in tree.splitlines():
        name = line.split()[0]
        assert not name.startswith(("cubecl", "tracel-llvm")) and name not in {
            "zerogravity-gpu", "zerogravity-serving", "ureq", "ureq-proto", "rustls", "url",
            "signal-hook", "signal-hook-registry"
        }, (selected, line)
web_tree = subprocess.check_output([
    "cargo", "tree", "--locked", "--offline", "-p", "zerogravity-cli", "--no-default-features",
    "--features", "web", "--edges", "normal,build", "--prefix", "none", "--format", "{p}"
], text=True)
for line in web_tree.splitlines():
    name = line.split()[0]
    assert not name.startswith(("cubecl", "tracel-llvm", "ratatui", "crossterm")) and name not in {
        "zerogravity-gpu", "zerogravity-serving", "zerogravity-cpu", "ureq", "ureq-proto", "rustls"
    }, ("web", line)
PYWORKSPACE

  echo "Checking CPU clippy (including explicit CPU diagnostics)..."
  cargo clippy "${cpu_args[@]}" --all-targets -- -D warnings
  ensure_loopback
  echo "Running CPU workspace tests..."
  cargo test "${cpu_args[@]}" --all-targets
}

check_sdk() {
  echo "Checking minimal core, CPU-free family/checkpoint and inspection-only CLI..."
  # Embedded SDK tests must run as package targets, not merely CLI dependencies.
  cargo test --locked --offline -p zerogravity --no-default-features --test fabric_sdk
  cargo test --locked --offline -p zerogravity --no-default-features --lib client::
  cargo test --locked --offline -p zerogravity --no-default-features --features serve --test fabric_sdk
  cargo clippy --locked --offline -p zerogravity --no-default-features --features mcp --all-targets -- -D warnings
  cargo test --locked --offline -p zerogravity --no-default-features --features mcp --test mcp
  cargo clippy --locked --offline -p zerogravity --no-default-features --features mcp-http --all-targets -- -D warnings
  cargo test --locked --offline -p zerogravity --no-default-features --features mcp-http --test mcp_http
  cargo check --locked --offline -p zerogravity-engine -p zerogravity-serving --no-default-features
  cargo check --locked --offline -p zerogravity-core --no-default-features
  cargo check --locked --offline -p zerogravity-model-qwen35 --no-default-features --features diagnostic-cpu-checkpoint
  cargo check --locked --offline -p zerogravity-model-gemma4 --no-default-features
  cargo test --locked --offline -p zerogravity --no-default-features --features model-gemma4 --test gemma_contract
  cargo check --locked --offline -p zerogravity-cli --no-default-features
  cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features web --all-targets -- -D warnings
}

check_cache() {
  echo "Checking optional local artifact-cache transactions and diagnostics..."
  cargo clippy --locked --offline -p zerogravity-artifacts --no-default-features --features cache --all-targets -- -D warnings
  cargo test --locked --offline -p zerogravity-artifacts --no-default-features --features cache --test cache_transactions
  cargo clippy --locked --offline -p zerogravity-artifacts --no-default-features --features cache,diagnostic-cache --all-targets -- -D warnings
  cargo test --locked --offline -p zerogravity-artifacts --no-default-features --features cache,diagnostic-cache --all-targets
}

check_references() {
    echo "Checking model-source reference contracts without model loads..."
    python3 -B -m unittest discover -s tools/model-correctness -p 'test_*.py'
    python3 -B -m unittest discover -s tools/qwen35-cuda-reference -p 'test_*.py'
    python3 -B -m unittest discover -s tools/qwen35-cuda-bundle -p 'test_*.py'
    python3 -B -m unittest discover -s tools/gemma4-tokenizer-reference -p test_contract.py
    python3 -B -m unittest discover -s tools/gemma4-e2b-ordinary-reference -p test_contract.py
    python3 -B -m unittest discover -s tools/qwen27b-initial-core-reference -p test_contract.py
    python3 -B -m unittest discover -s tools/qwen27b-layer9-prefix-reference -p test_contract.py
    python3 -B -m unittest discover -s tools/qwen27b-natural-full-window-reference -p test_contract.py
    python3 -B -m unittest discover -s tools/qwen27b-hip-qualification -p test_natural_semantic.py
    echo "Checking source-only HIP row-cache and Vulkan report contracts..."
    python3 -B -m unittest discover -s tools/gemma4-hip-qualification -p test_row_traffic.py
    python3 -B -m unittest discover -s tools/vulkan-gemma-qualification -p test_report_contract.py
}

check_cpu_product() {
    echo "Checking explicit HTTP-free cache loading and shared CPU preparation..."
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features cache --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features cache --all-targets
    # Preserve the former CPU product coverage independently of the full CLI default.
    cpu_product='zerogravity-cli/cpu,zerogravity-cli/model-qwen35,zerogravity-cli/text,zerogravity-cli/tui,zerogravity-cli/web,zerogravity-cli/cache'
    cargo clippy --locked --offline -p zerogravity -p zerogravity-cli --no-default-features --features "$cpu_product" --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity -p zerogravity-cli --no-default-features --features "$cpu_product" --all-targets
}

check_serving() {
    echo "Checking optional acquisition with isolated loopback fixtures..."
    echo "Checking serving shutdown and owned provider stop evidence..."
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features serve --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features serve --all-targets
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features cpu,model-qwen35,serve --test run_unified operational_logging_modes_preserve_output_and_diagnostics
    cargo test --locked --offline -p zerogravity --no-default-features --features model-bert-cpu-candidate,serve --test embedding_candidate
    python3 -B tools/test-serve-lifecycle.py
    python3 -B tools/serve-compare.py --self-test
    python3 -B tools/serve-matrix.py --self-test
}

check_native_protocol() {
    cargo clippy --locked --offline -p zerogravity-artifacts --no-default-features --features acquisition --all-targets -- -D warnings
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features acquisition --all-targets -- -D warnings
    cargo clippy --locked --offline -p zerogravity --no-default-features --features native --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity --no-default-features --features native --test native --test control --test process
    cargo clippy --locked --offline -p zerogravity --no-default-features --features acquisition,mcp-http,native --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity --no-default-features --features acquisition,mcp-http,native --test mcp --test mcp_http --test native --test control --test process
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features native --all-targets -- -D warnings
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features mcp --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features mcp --test process
}

check_native_ui() {
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features web,native,tui --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features web,native --test web_attach --test ui_attach
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features tui,native --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features tui,native --test tui_attach
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features tui,native,cache --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features tui,native,acquisition --test tui_attach
    cargo check --locked --offline -p zerogravity-cli --no-default-features --features cpu,model-qwen35,text,tui,web,acquisition
}

check_acquisition() {
    cargo clippy --locked --offline -p zerogravity-artifacts --no-default-features --features acquisition,diagnostic-acquisition,diagnostic-cache --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-artifacts --no-default-features --features acquisition,diagnostic-acquisition,diagnostic-cache --all-targets
    cargo clippy --locked --offline -p zerogravity-cli --no-default-features --features acquisition,diagnostic-acquisition --all-targets -- -D warnings
    cargo test --locked --offline -p zerogravity-cli --no-default-features --features acquisition,diagnostic-acquisition --all-targets
}

check_portable_release() {
  echo "Building the portable CPU release CLI..."
  cargo build --locked --offline --release --no-default-features -p zerogravity-cli --bin zerogravity --features cpu,model-qwen35,text,tui,web
  ./target/release/zerogravity --version

  if [[ "$(uname -s)" == Linux ]]; then
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity --appearance-fixture
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity --mouse-fixture
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity --controls-fixture
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity --editor-fixture
    python3 -B crates/zerogravity-cli/tests/fixtures/tui_shell.py ./target/release/zerogravity --ergonomics-fixture
    python3 -B crates/zerogravity-cli/tests/fixtures/web_shell.py ./target/release/zerogravity
  fi

  printf 'Running offline installer integrity fixture...\n'
  ./scripts/test-install.sh ./target/release/zerogravity

  if command -v shellcheck >/dev/null 2>&1; then
    echo "Linting shell entry points..."
    shellcheck install.sh scripts/build-release-artifacts.sh scripts/build-linux-release.sh scripts/check.sh scripts/test-install.sh scripts/cuda-nix-include-view.sh
  fi
}

check_tooling() {
  echo "Checking local OpenAI SSE benchmark contract..."
  python3 tools/serve-bench.py --self-test

  if command -v alejandra >/dev/null 2>&1; then
    echo "Checking Nix formatting..."
    alejandra --check flake.nix nix/*.nix nix/tests/*.nix
  fi

  if command -v python3 >/dev/null 2>&1; then
    echo "Checking CPU qualification scripts without downloading model weights..."
    python3 - <<'PYCOMPILE'
import ast
from pathlib import Path
for path in sorted(Path('scripts').glob('*.py')):
    ast.parse(path.read_text(), filename=str(path))
PYCOMPILE
    python3 scripts/compare-qwen-layers.py --self-test
    python3 scripts/cpu-qualification-gate.py --self-test
    python3 -B scripts/test-cpu-qualification-gate.py
    python3 scripts/compare-attention-value.py --self-test
    python3 scripts/test-numeric-resume.py
    python3 scripts/test-native-gpu.py
  fi
}

completed=()
for phase in "${phases[@]}"; do
  if ! want_phase "$phase"; then continue; fi
  if linux_only "$phase" && ! "$is_linux"; then
    printf '== %s: skipped (requires Linux) ==\n' "$phase"
    continue
  fi
  printf '== %s: start ==\n' "$phase"
  case "$phase" in source|gpu|cpu) ;; *) ensure_loopback ;; esac
  "check_${phase//-/_}"
  completed+=("$phase")
  printf '== %s: passed ==\n' "$phase"
done
if "$full"; then
  echo "Zerogravity workspace quality gates passed (physical qualification requires separate explicit gates)."
else
  printf 'Selected validation phases passed: %s\n' "${completed[*]}"
fi
