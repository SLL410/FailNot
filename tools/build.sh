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

# Model family selection: all (default: 26B + 31B + Qwen4), 26b, 31b, qwen4,
# or a comma-separated subset (e.g. "26b,qwen4").
G4_MODELS="${G4_MODELS:-all}"
ENABLE_26B=OFF
ENABLE_31B=OFF
ENABLE_QWEN4=OFF
IFS=',' read -r -a _g4_model_items <<< "${G4_MODELS,,}"
for _m in "${_g4_model_items[@]}"; do
  _m="${_m//[[:space:]]/}"
  [[ -n "$_m" ]] || continue
  case "$_m" in
    all)
      ENABLE_26B=ON
      ENABLE_31B=ON
      ENABLE_QWEN4=ON
      ;;
    26b)
      ENABLE_26B=ON
      ;;
    31b)
      ENABLE_31B=ON
      ;;
    qwen4)
      ENABLE_QWEN4=ON
      ;;
    *)
      echo "error: invalid G4_MODELS='$G4_MODELS' (expected all, 26b, 31b, qwen4, or comma-separated subset)" >&2
      exit 1
      ;;
  esac
done
if [[ "$ENABLE_26B" == "OFF" && "$ENABLE_31B" == "OFF" && "$ENABLE_QWEN4" == "OFF" ]]; then
  echo "error: G4_MODELS='$G4_MODELS' selected no model engines" >&2
  exit 1
fi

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
  -DG4_ENABLE_QWEN4_35B="$ENABLE_QWEN4"
)
if [[ -n "${G4_MODEL:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MODEL="$G4_MODEL")
fi
if [[ -n "${G4_MODEL_31B:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MODEL_31B="$G4_MODEL_31B")
fi
if [[ -n "${G4_MODEL_QWEN4:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MODEL_QWEN4="$G4_MODEL_QWEN4")
fi
if [[ -n "${G4_MTP_MODEL:-}" ]]; then
  CMAKE_ARGS+=(-DG4_MTP_MODEL="$G4_MTP_MODEL")
fi

echo "Configuring with ROCM_ROOT=$ROCM_ROOT HIP_COMPILER=$HIP_COMPILER G4_MODELS=${G4_MODELS,,} HIP_ARCH=$HIP_ARCH"
cmake "${CMAKE_ARGS[@]}" "$@"
cmake --build "$BUILD_DIR" --parallel "$JOBS"
