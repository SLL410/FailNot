#!/usr/bin/env bash
set -euo pipefail
module_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:?Usage: bash build.sh OUTPUT_DIRECTORY}"

ROCM_ROOT="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"
LLVM_BIN=""
for cand in "$ROCM_ROOT/llvm/bin" "$ROCM_ROOT/lib/llvm/bin"; do
  if [[ -x "$cand/clang" && -x "$cand/ld.lld" ]]; then
    LLVM_BIN="$cand"
    break
  fi
done
CLANG="${LLVM_BIN:+$LLVM_BIN/}clang"
LLD="${LLVM_BIN:+$LLVM_BIN/}ld.lld"

mkdir -p -- "$output_dir"
python3 "$module_dir/specialize.py" "$output_dir/pv.s"
"$CLANG" -target amdgcn-amd-amdhsa -mcpu=gfx1100 -c "$output_dir/pv.s" -o "$output_dir/pv.o"
"$LLD" -shared "$output_dir/pv.o" -o "$output_dir/pv.hsaco"
sha256sum "$module_dir/kernel8_batched_gmem.s" "$output_dir/pv.hsaco"
