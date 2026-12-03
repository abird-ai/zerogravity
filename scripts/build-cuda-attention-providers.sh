#!/usr/bin/env bash
# Standalone GNU/Linux provider build. Use the pinned inputs from nix develop .#gpu.
# No Cargo, device discovery or kernel launches. NVCC may override the compiler.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
  printf 'Usage: %s OUTPUT_DIR [all|flash-attn|flashinfer]\n' "$0" >&2
  exit 2
fi
provider=${2:-all}
case $provider in all|flash-attn|flashinfer) ;; *) echo "Unknown provider: $provider" >&2; exit 2 ;; esac
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
bridges=$root/crates/zerogravity-gpu/vendor/cubecl-cuda/src/owned_command
out=$(realpath -m -- "$1")
mkdir -p -- "$out/licenses"
build=$(mktemp -d -- "${TMPDIR:-/tmp}/zg-cuda-attn.XXXXXX")
map=$build/exports.map
trap 'rm -f -- "$build"/*; rmdir -- "$build"' EXIT
printf '{ global: zg_fa2_*_v3; zg_flashinfer_*_v2; zg_flashinfer_bf16_hdim256_mma_decode*_v3; local: *; };\n' > "$map"

: "${ZEROGRAVITY_CUDART_LIB:?CUDA runtime library directory required}"
common=(-std=c++17 -O3 --use_fast_math --expt-relaxed-constexpr --shared --cudart shared
        -Xcompiler=-fPIC -Xlinker=--no-undefined "-Xlinker=--version-script=$map")
sdk=()
if [[ -n ${CUDA_PATH:-} ]]; then
  sdk+=("-I$CUDA_PATH/include" "-I$CUDA_PATH/include/cccl")
fi
# The exact GNU -l: filename keeps the SDK stub link-only under Nix's ld
# wrapper (no stubs dir in RUNPATH); libcuda.so.1 must come from the host.
link=("-L$ZEROGRAVITY_CUDART_LIB" "-L$ZEROGRAVITY_CUDART_LIB/stubs" -l:libcuda.so)
nvcc=${NVCC:-nvcc}
install -m644 -- "$root/LICENSE" "$out/licenses/ZeroGravity.txt"

if [[ $provider != flashinfer ]]; then
  src=${ZEROGRAVITY_FLASH_ATTN_SRC:?pinned FlashAttention source required}
  cutlass=${ZEROGRAVITY_FLASH_ATTN_CUTLASS:?pinned CUTLASS source required}
  # Copy only the patched headers and their quoted-include chain; keep Nix inputs immutable.
  headers=$src/csrc/flash_attn/src
  install -m644 -- "$headers"/{flash_fwd_hdim256_bf16_causal_sm80.cu,flash_fwd_launch_template.h,flash_fwd_kernel.h,flash.h,softmax.h} "$build/"
  # v3 requires the corrected reference patch, including NaN denominator propagation.
  patch --batch --forward --fuzz=0 --no-backup-if-mismatch --reject-file=- -d "$build" -p1 \
    < "$bridges/flash_attn/reference.patch"
  "$nvcc" "${common[@]}" -lineinfo \
    -DFLASHATTENTION_DISABLE_BACKWARD -DFLASHATTENTION_DISABLE_DROPOUT \
    -DFLASHATTENTION_DISABLE_ALIBI -DFLASHATTENTION_DISABLE_SOFTCAP \
    -DFLASHATTENTION_DISABLE_LOCAL -DFLASHATTENTION_DISABLE_UNEVEN_K \
    -gencode arch=compute_80,code=sm_80 -gencode arch=compute_80,code=compute_80 \
    "-I$build" "-I$bridges/flash_attn/shim" "-I$src/csrc/flash_attn" "-I$headers" \
    "-I$src/csrc/common" "-I$cutlass/include" "${sdk[@]}" \
    "$bridges/flash_attn/bridge.cu" "${link[@]}" -o "$out/libzg_flash_attn_fa2.so"
  install -m644 -- "$src/LICENSE" "$out/licenses/FlashAttention.txt"
  install -m644 -- "$src/AUTHORS" "$out/licenses/FlashAttention-AUTHORS.txt"
  install -m644 -- "$cutlass/LICENSE.txt" "$out/licenses/CUTLASS.txt"
fi

if [[ $provider != flash-attn ]]; then
  src=${ZEROGRAVITY_FLASHINFER_SRC:?pinned FlashInfer source required}
  fi_flags=(-DNDEBUG -DFLASHINFER_ENABLE_BF16 "-I$src/3rdparty/cccl/libcudacxx/include"
            "-I$src/3rdparty/cccl/cub" "-I$src/include" "${sdk[@]}")
  headers=$src/include/flashinfer/attention
  install -m644 -- "$headers/prefill.cuh" "$build/prefill.cuh"
  patch --batch --forward --fuzz=0 --no-backup-if-mismatch --reject-file=- -d "$build" -p1 \
    < "$bridges/flashinfer/reference.patch"
  # Only the MMA TU sees the patched header. Native SM86 image; no PTX fallback.
  "$nvcc" -std=c++17 -O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-fPIC -c \
    -gencode arch=compute_86,code=sm_86 "-I$build" "-I$headers" "${fi_flags[@]}" \
    "$bridges/flashinfer/mma_decode.cu" -o "$build/mma_decode.o"
  "$nvcc" "${common[@]}" "${fi_flags[@]}" \
    -gencode arch=compute_80,code=compute_80 -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    "$bridges/flashinfer/bridge.cu" "$build/mma_decode.o" "${link[@]}" -o "$out/libzg_flashinfer_decode.so"
  install -m644 -- "$src/LICENSE" "$out/licenses/FlashInfer.txt"
fi
