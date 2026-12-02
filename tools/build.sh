#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

find_hip_compiler() {
  local root="$1"
  for cand in \
    "$root/llvm/bin/clang++" \
    "$root/lib/llvm/bin/clang++" \
    "$root/bin/clang++" \
    "$root/bin/hipcc"; do
    if [[ -x "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

# Auto-detect ROCm/HIP toolchain without pinning a specific ROCm version or path.
ROCM_ROOT=""
HIP_COMPILER=""
CANDIDATES=()
for v in "${ROCM_PATH:-}" "${ROCM_HOME:-}" "${HIP_PATH:-}"; do
  [[ -n "$v" ]] && CANDIDATES+=("$v")
done
if command -v hipcc >/dev/null 2>&1; then
  hipcc_bin="$(readlink -f "$(command -v hipcc)")"
  CANDIDATES+=("$(dirname "$(dirname "$hipcc_bin")")")
fi
for d in /opt/rocm /opt/rocm-*; do
  [[ -d "$d" ]] && CANDIDATES+=("$d")
done

for cand in "${CANDIDATES[@]}"; do
  if [[ -d "$cand" ]]; then
    if comp="$(find_hip_compiler "$cand" 2>/dev/null)"; then
      ROCM_ROOT="$cand"
      HIP_COMPILER="$comp"
      break
    fi
  fi
done

if [[ -z "$ROCM_ROOT" || -z "$HIP_COMPILER" ]]; then
  echo "error: ROCm/HIP SDK not found. Set ROCM_PATH or install ROCm under /opt/rocm." >&2
  exit 1
fi

# Model family selection: all (default: 26B + 31B), 26b (26B-A4B MoE only), or 31b (31B Dense + MTP only).
G4_MODELS="${G4_MODELS:-all}"
case "${G4_MODELS,,}" in
  all)
    ENABLE_26B=ON
    ENABLE_31B=ON
    ;;
  26b)
    ENABLE_26B=ON
    ENABLE_31B=OFF
    ;;
  31b)
    ENABLE_26B=OFF
    ENABLE_31B=ON
    ;;
  *)
    echo "error: invalid G4_MODELS='$G4_MODELS' (expected all, 26b, or 31b)" >&2
    exit 1
    ;;
esac

# Target GPU architectures: single arch (gfx1100, gfx1200, gfx1201) or semicolon/comma-separated
# multi-arch fat binary (e.g. HIP_ARCH="gfx1100;gfx1201").
BUILD_DIR="${G4_BUILD_DIR:-build}"
HIP_ARCH="${HIP_ARCH:-gfx1100}"
HIP_ARCH="${HIP_ARCH//,/;}"
JOBS="${G4_JOBS:-$(nproc 2>/dev/null || echo 4)}"

CMAKE_ARGS=(
  -S . -B "$BUILD_DIR" -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_HIP_COMPILER="$HIP_COMPILER"
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_ROOT"
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT"
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH"
  -DG4_ENABLE_GEMMA4_26B="$ENABLE_26B"
  -DG4_ENABLE_GEMMA4_31B="$ENABLE_31B"
)
if [[ -n "${G4_MODEL:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MODEL="$G4_MODEL")
fi
if [[ -n "${G4_MODEL_31B:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MODEL_31B="$G4_MODEL_31B")
fi
if [[ -n "${G4_MTP_MODEL:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MTP_MODEL="$G4_MTP_MODEL")
fi

echo "Configuring with ROCM_ROOT=$ROCM_ROOT HIP_COMPILER=$HIP_COMPILER G4_MODELS=${G4_MODELS,,} HIP_ARCH=$HIP_ARCH"
cmake "${CMAKE_ARGS[@]}" "$@"
cmake --build "$BUILD_DIR" --parallel "$JOBS"
