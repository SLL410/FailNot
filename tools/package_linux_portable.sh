#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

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
      ROCM_ROOT="$(readlink -f "$cand")"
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
    MODEL_SLUG="all"
    ;;
  26b)
    ENABLE_26B=ON
    ENABLE_31B=OFF
    MODEL_SLUG="26b"
    ;;
  31b)
    ENABLE_26B=OFF
    ENABLE_31B=ON
    MODEL_SLUG="31b"
    ;;
  *)
    echo "error: invalid G4_MODELS='$G4_MODELS' (expected all, 26b, or 31b)" >&2
    exit 1
    ;;
esac

# Accept single arch (gfx1100, gfx1200, gfx1201) or semicolon/comma-separated multi-arch ("gfx1100;gfx1201").
HIP_ARCH="${HIP_ARCH:-gfx1100}"
HIP_ARCH="${HIP_ARCH//,/;}"
ARCH_SLUG=""
IFS=';' read -r -a TARGET_ARCHES <<< "$HIP_ARCH"
for raw_arch in "${TARGET_ARCHES[@]}"; do
  base_arch="${raw_arch%%:*}"
  [[ -n "$base_arch" ]] || continue
  if [[ -n "$ARCH_SLUG" ]]; then
    ARCH_SLUG="${ARCH_SLUG}-${base_arch}"
  else
    ARCH_SLUG="$base_arch"
  fi
done
if [[ -z "$ARCH_SLUG" ]]; then
  echo "error: HIP_ARCH must specify at least one GPU target (e.g. gfx1100, gfx1201, or gfx1100;gfx1201)" >&2
  exit 1
fi

BUILD_DIR="${G4_PORTABLE_BUILD_DIR:-build-linux-portable-${MODEL_SLUG}-${ARCH_SLUG}}"
BUNDLE_NAME="${G4_BUNDLE_NAME:-failnot-gemma4-${MODEL_SLUG}-${ARCH_SLUG}-linux-x64-portable}"
DIST_ROOT="${G4_DIST_DIR:-dist}"
STAGE_DIR="$DIST_ROOT/$BUNDLE_NAME"
ARCHIVE_PATH="$DIST_ROOT/${BUNDLE_NAME}.tar.gz"
JOBS="${G4_JOBS:-$(nproc 2>/dev/null || echo 4)}"

echo "Building pure-native Linux portable binaries (ROCM_ROOT=$ROCM_ROOT, G4_MODELS=$MODEL_SLUG, HIP_ARCH=$HIP_ARCH)..."
rm -rf "$BUILD_DIR"
cmake -S . -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$HIP_COMPILER" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_ROOT" \
  -DCMAKE_PREFIX_PATH="$ROCM_ROOT" \
  -DCMAKE_HIP_ARCHITECTURES="$HIP_ARCH" \
  -DG4_ENABLE_GEMMA4_26B="$ENABLE_26B" \
  -DG4_ENABLE_GEMMA4_31B="$ENABLE_31B" \
  -DBUILD_TESTING=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_INSTALL_RPATH='$ORIGIN/lib' \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--disable-new-dtags"

cmake --build "$BUILD_DIR" --target g4_infer failnot-server g4_engine_bench g4_inspect g4_device_probe --parallel "$JOBS"

echo "Staging portable bundle in $STAGE_DIR..."
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/lib" "$STAGE_DIR/lib/rocm_sysdeps/lib" "$STAGE_DIR/model" "$STAGE_DIR/mmproj"
[[ -f model/README.md ]] && cp -f model/README.md "$STAGE_DIR/model/README.md"
[[ -f mmproj/README.md ]] && cp -f mmproj/README.md "$STAGE_DIR/mmproj/README.md"

BINS=(g4_infer failnot-server g4_engine_bench g4_inspect g4_device_probe)
for b in "${BINS[@]}"; do
  cp -f "$BUILD_DIR/$b" "$STAGE_DIR/$b"
  chmod 755 "$STAGE_DIR/$b"
done

# Collect all transitive ROCm/HIP shared libraries resolved under ROCM_ROOT.
declare -A COPIED_LIBS=()
collect_deps() {
  local target="$1"
  while IFS= read -r line; do
    local soname path
    if [[ "$line" =~ ^[[:space:]]*([^[:space:]]+)[[:space:]]*=\>[[:space:]]*([^[:space:]]+) ]]; then
      soname="${BASH_REMATCH[1]}"
      path="${BASH_REMATCH[2]}"
      [[ "$path" == "$ROCM_ROOT/"* ]] || continue
      local rel="${path#"$ROCM_ROOT/"}"
      local dst="$STAGE_DIR/$rel"
      local dst_dir
      dst_dir="$(dirname "$dst")"
      if [[ -z "${COPIED_LIBS["$dst"]:-}" ]]; then
        COPIED_LIBS["$dst"]=1
        mkdir -p "$dst_dir"
        cp -L "$path" "$dst"
        chmod 755 "$dst"
      fi
    fi
  done < <(LD_LIBRARY_PATH="$ROCM_ROOT/lib:$ROCM_ROOT/lib/rocm_sysdeps/lib" ldd "$target" 2>/dev/null || true)
}

for b in "${BINS[@]}"; do
  collect_deps "$STAGE_DIR/$b"
done

# Bundle Tensile / hipBLASLt kernel tables.
if [[ -d "$ROCM_ROOT/lib/rocblas/library" ]]; then
  mkdir -p "$STAGE_DIR/lib/rocblas"
  cp -aL "$ROCM_ROOT/lib/rocblas/library" "$STAGE_DIR/lib/rocblas/library"
fi
if [[ -d "$ROCM_ROOT/lib/hipblaslt/library" ]]; then
  mkdir -p "$STAGE_DIR/lib/hipblaslt"
  cp -aL "$ROCM_ROOT/lib/hipblaslt/library" "$STAGE_DIR/lib/hipblaslt/library"
fi

# Bundle kpack device code archives for all targeted architectures (ROCm kpack SDKs).
for raw_arch in "${TARGET_ARCHES[@]}"; do
  base_arch="${raw_arch%%:*}"
  [[ -n "$base_arch" ]] || continue
  if [[ -f "$ROCM_ROOT/.kpack/blas_lib_${base_arch}.kpack" ]]; then
    mkdir -p "$STAGE_DIR/.kpack"
    cp -L "$ROCM_ROOT/.kpack/blas_lib_${base_arch}.kpack" "$STAGE_DIR/.kpack/"
  fi
done

# Write shared runtime environment resolver used by wrapper scripts (supports single-arch,
# multi-arch, and heterogeneous mixed-GPU RDNA3+RDNA4 hosts without locking hipBLASLt to 1 arch).
cat > "$STAGE_DIR/lib/resolve_rocm_env.sh" << 'EOF'
# Sourced by launcher scripts to configure LD_LIBRARY_PATH and Tensile library paths
# cleanly for single-arch (gfx1100 / gfx1200 / gfx1201), multi-arch, and mixed-GPU
# (e.g., RDNA3 gfx1100 + RDNA4 gfx1201 on the same host) bundles.
export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCBLAS_TENSILE_LIBPATH="${ROCBLAS_TENSILE_LIBPATH:-$ROOT/lib/rocblas/library}"
if [[ -z "${HIPBLASLT_TENSILE_LIBPATH:-}" ]]; then
  _lt_root="$ROOT/lib/hipblaslt/library"
  _arch_dirs=()
  if [[ -d "$_lt_root" ]]; then
    for _d in "$_lt_root"/gfx*; do
      [[ -d "$_d" ]] && _arch_dirs+=("$_d")
    done
  fi
  if [[ "${#_arch_dirs[@]}" -gt 1 ]]; then
    # Multi-arch bundle: keep root path so heterogeneous RDNA3+RDNA4 hosts resolve each
    # GPU's Tensile library independently instead of locking to a single arch subdir.
    export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
  elif [[ "${#_arch_dirs[@]}" -eq 1 ]]; then
    _distinct_arches=()
    if [[ -x "$ROOT/g4_device_probe" ]]; then
      _probe_out="$("$ROOT/g4_device_probe" 2>/dev/null || true)"
      while [[ "$_probe_out" =~ \"gfx_target\":\"([^\":]+) ]]; do
        _arch="${BASH_REMATCH[1]}"
        _probe_out="${_probe_out#*"${BASH_REMATCH[0]}"}"
        _seen=0
        for _a in "${_distinct_arches[@]}"; do
          [[ "$_a" == "$_arch" ]] && _seen=1 && break
        done
        [[ "$_seen" -eq 0 ]] && _distinct_arches+=("$_arch")
      done
    fi
    if [[ "${#_distinct_arches[@]}" -gt 1 ]]; then
      export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
    else
      export HIPBLASLT_TENSILE_LIBPATH="${_arch_dirs[0]}"
    fi
    unset _distinct_arches _probe_out _arch _seen _a
  else
    export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
  fi
  unset _lt_root _arch_dirs _d
fi
EOF
chmod 644 "$STAGE_DIR/lib/resolve_rocm_env.sh"

# Bundle amdgpu.ids if provided by rocm_sysdeps.
if [[ -f "$ROCM_ROOT/lib/rocm_sysdeps/share/libdrm/amdgpu.ids" ]]; then
  mkdir -p "$STAGE_DIR/lib/rocm_sysdeps/share/libdrm"
  cp -L "$ROCM_ROOT/lib/rocm_sysdeps/share/libdrm/amdgpu.ids" "$STAGE_DIR/lib/rocm_sysdeps/share/libdrm/"
fi

# Write self-contained launcher scripts.
cat > "$STAGE_DIR/run_gemma4.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/lib/resolve_rocm_env.sh"

if [[ $# -ge 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  cat << 'USAGE'
Usage: ./run_gemma4.sh [model_path_or_name] [extra g4_infer args...]

Model & projector discovery:
  Place .gguf checkpoints in ./model and optional vision projectors in ./mmproj.
  Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in ./model.
  --list-models                List discovered models in model/ and projectors in mmproj/
  --model-dir <DIR>            Override model directory (env: G4_MODEL_DIR)
  --mmproj-dir <DIR>           Override mmproj directory (env: G4_MMPROJ_DIR)

Speed & MTP speculative modes (default: lossless skip0 prefill + two_pass verify):
  --fast | --no-fast           Unified fast mode (env: G4_FAST=1): enables ULTRA_FAST prefill
                               and, when --mtp-model is attached, fast_fp16 verify + fastest MTP schedule
  --mtp-model <path|name|auto> Opt-in Gemma 4 26B/31B MTP assistant GGUF (omitted = +0 B VRAM)
  G4_ULTRA_FAST=1              Ultra-fast skip3 1-pass prefill mode
  G4_FP16_PREFILL_FAST_WMMA=0  0-bit exact FP32 prefill mode

Sampling modes (default: non-greedy --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05):
  --greedy                     Deterministic exact argmax decoding

KV cache quantization & paged global KV pool (default: --kv-format f16, max context 262144):
  --kv-k-format <f16|q8_0|q4_0> --kv-v-format <f16|q8_0|q4_0>
  --paged-kv --kv-pool-tokens <N|auto>

Opt-in multimodal vision (omitted = strictly text-only, +0 B VRAM):
  --mmproj <path|name|auto> --image <path> [--vision-max-tokens <70|140|280|560|1120>]
USAGE
  exit 0
fi

MODEL_ARGS=()
if [[ $# -eq 0 ]]; then
  MODEL_ARGS=(--model auto)
elif [[ "$1" != -* ]]; then
  MODEL_ARGS=(--model "$1")
  shift
fi
exec "$ROOT/g4_infer" "${MODEL_ARGS[@]}" --diagnostic run \
  --kv-format f16 --backend packed4 --prefill-backend wmma \
  --prefill-chunk 1024 --fast-attention --tiled-prefill-attention \
  --decode-graph "$@"
EOF
chmod 755 "$STAGE_DIR/run_gemma4.sh"

cat > "$STAGE_DIR/bench_gemma4.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/lib/resolve_rocm_env.sh"

if [[ $# -lt 1 ]]; then
  echo "Usage: ./bench_gemma4.sh <path/to/model.gguf> [extra g4_engine_bench args...]"
  exit 1
fi

MODEL="$1"
shift
exec "$ROOT/g4_engine_bench" --model "$MODEL" \
  --concurrency 1 --context 16384 --kv-format f16 --backend packed4 \
  --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 \
  --fast-attention --tiled-prefill-attention --decode-graph \
  --execution batched_decode --local-attention-splits 32 --global-attention-splits 32 \
  --prompt-tokens 5000 --generated-tokens 64 --warmup 1 --repetitions 1 \
  --diagnostic linux_portable "$@"
EOF
chmod 755 "$STAGE_DIR/bench_gemma4.sh"

cat > "$STAGE_DIR/serve_gemma4.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/lib/resolve_rocm_env.sh"

if [[ $# -ge 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  cat << 'USAGE'
Usage: ./serve_gemma4.sh [model_path_or_name] [extra failnot-server args...]

Model & projector discovery:
  Place .gguf checkpoints in ./model and optional vision projectors in ./mmproj.
  Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in ./model.
  --list-models                List discovered models in model/ and projectors in mmproj/
  --model-dir <DIR>            Override model directory (env: G4_MODEL_DIR)
  --mmproj-dir <DIR>           Override mmproj directory (env: G4_MMPROJ_DIR)

Default: OpenAI-compatible HTTP/SSE server on http://127.0.0.1:8080
  --host 0.0.0.0 --port 8080
  --fast | --no-fast           Unified fast mode (env: G4_FAST=1; opt-in --mtp-model stays explicit)
  --mtp-model <path|name|auto> Opt-in Gemma 4 26B/31B MTP assistant GGUF
  --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144
  --prefix-cache | --no-prefix-cache | --shared-prefix-cache
  --mmproj <path|name|auto> [--vision-max-tokens <70|140|280|560|1120>]
  --thinking | --no-thinking | --thinking-budget <N>
  --temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0
USAGE
  exit 0
fi

if [[ $# -eq 0 ]]; then
  exec "$ROOT/failnot-server"
elif [[ "$1" == -* ]]; then
  exec "$ROOT/failnot-server" "$@"
else
  MODEL="$1"
  shift
  exec "$ROOT/failnot-server" --model "$MODEL" "$@"
fi
EOF
chmod 755 "$STAGE_DIR/serve_gemma4.sh"

# Copy the project license and notices for embedded code.
cp -f LICENSE "$STAGE_DIR/LICENSE"
for doc in README.md README.ko.md README.ja.md README.zh-CN.md; do
  [[ -f "$doc" ]] && cp -f "$doc" "$STAGE_DIR/$doc"
done
if [[ -d docs ]]; then
  mkdir -p "$STAGE_DIR/docs"
  for doc in docs/*.md; do
    [[ -f "$doc" ]] && cp -f "$doc" "$STAGE_DIR/$doc"
  done
fi
[[ -f src/blas_local_pv/LICENSE ]] && cp -f src/blas_local_pv/LICENSE "$STAGE_DIR/LICENSE.blas_local_pv.txt"
[[ -f third_party/stb/LICENSE ]] && cp -f third_party/stb/LICENSE "$STAGE_DIR/LICENSE.stb.txt"
[[ -f src/blas_local_pv/LICENSE ]] && install -Dm644 src/blas_local_pv/LICENSE "$STAGE_DIR/src/blas_local_pv/LICENSE"
[[ -f third_party/stb/LICENSE ]] && install -Dm644 third_party/stb/LICENSE "$STAGE_DIR/third_party/stb/LICENSE"
[[ -f third_party/ggml/LICENSE ]] && install -Dm644 third_party/ggml/LICENSE "$STAGE_DIR/third_party/ggml/LICENSE"

# Retain the SDK's directory names so each notice stays identifiable.
for notice_dir in share/doc share/licenses lib/rocm_sysdeps/share/doc lib/rocm_sysdeps/share/licenses; do
  [[ -d "$ROCM_ROOT/$notice_dir" ]] || continue
  while IFS= read -r -d '' notice; do
    relative_path="${notice#"$ROCM_ROOT/"}"
    install -Dm644 "$notice" "$STAGE_DIR/licenses/rocm/$relative_path"
  done < <(find -L "$ROCM_ROOT/$notice_dir" -type f \
    \( -iname 'license*' -o -iname '*licenses*' -o -iname 'notice*' -o -iname 'copying*' -o -name copyright \) -print0)
done

echo "Creating compressed archive $ARCHIVE_PATH..."
rm -f "$ARCHIVE_PATH" "${ARCHIVE_PATH}.sha256"
if command -v pigz >/dev/null 2>&1; then
  tar -C "$DIST_ROOT" -cf - "$BUNDLE_NAME" | pigz -6 > "$ARCHIVE_PATH"
else
  tar -C "$DIST_ROOT" -czf "$ARCHIVE_PATH" "$BUNDLE_NAME"
fi
(cd "$DIST_ROOT" && sha256sum "$(basename "$ARCHIVE_PATH")" > "$(basename "$ARCHIVE_PATH").sha256")

ls -lh "$ARCHIVE_PATH" "${ARCHIVE_PATH}.sha256"
cat "${ARCHIVE_PATH}.sha256"
