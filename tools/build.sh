#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /opt/gemma4-rocm10.2/env.sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM_HOME/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_HOME" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DG4_MODEL="$PWD/gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf" "$@"
cmake --build build --parallel 4
