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
if [[ "$ENABLE_26B" == "ON" && "$ENABLE_31B" == "ON" && "$ENABLE_QWEN4" == "ON" ]]; then
  MODEL_SLUG="all"
else
  _slug_parts=()
  [[ "$ENABLE_26B" == "ON" ]] && _slug_parts+=(26b)
  [[ "$ENABLE_31B" == "ON" ]] && _slug_parts+=(31b)
  [[ "$ENABLE_QWEN4" == "ON" ]] && _slug_parts+=(qwen4)
  MODEL_SLUG="$(IFS='-'; echo "${_slug_parts[*]}")"
fi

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
  -DG4_ENABLE_QWEN4_35B="$ENABLE_QWEN4" \
  -DBUILD_TESTING=OFF \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
  -DCMAKE_INSTALL_RPATH='$ORIGIN/lib:$ORIGIN/lib/rocm_sysdeps/lib' \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,--disable-new-dtags" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--disable-new-dtags"

cmake --build "$BUILD_DIR" --target failnot_engine g4_infer failnot-server g4_engine_bench g4_inspect g4_device_probe --parallel "$JOBS"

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

if [[ ! -f "$BUILD_DIR/libfailnot_engine.so" ]]; then
  echo "error: expected shared engine library missing: $BUILD_DIR/libfailnot_engine.so" >&2
  exit 1
fi
shopt -s nullglob
for _eng in "$BUILD_DIR"/libfailnot_engine.so*; do
  [[ -e "$_eng" ]] || continue
  _eng_base="$(basename "$_eng")"
  if [[ "$_eng_base" == "libfailnot_engine.so" || "$_eng_base" =~ ^libfailnot_engine\.so\.[0-9] ]]; then
    cp -a "$_eng" "$STAGE_DIR/lib/"
    if [[ ! -L "$STAGE_DIR/lib/$_eng_base" ]]; then
      chmod 755 "$STAGE_DIR/lib/$_eng_base"
    fi
  fi
done
shopt -u nullglob
unset _eng _eng_base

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

collect_deps "$STAGE_DIR/lib/libfailnot_engine.so"
for b in "${BINS[@]}"; do
  collect_deps "$STAGE_DIR/$b"
done

# Bundle Tensile / hipBLASLt kernel tables (filtering both rocblas and hipblaslt to TARGET_ARCHES when present).
if [[ -d "$ROCM_ROOT/lib/rocblas/library" ]]; then
  _rb_src="$ROCM_ROOT/lib/rocblas/library"
  _rb_dst="$STAGE_DIR/lib/rocblas/library"
  _rb_arch_files=()
  _rb_common_files=()
  _rb_matched_dirs=()
  declare -A _RB_SEEN_ARCH=()
  while IFS= read -r -d '' _rb_f; do
    _rb_base="$(basename "$_rb_f")"
    _rb_hit=0
    for raw_arch in "${TARGET_ARCHES[@]}"; do
      base_arch="${raw_arch%%:*}"
      [[ -n "$base_arch" ]] || continue
      if [[ "${_rb_base,,}" =~ (^|[^[:alnum:]])${base_arch,,}([^[:alnum:]]|$) ]]; then
        _rb_hit=1
        _RB_SEEN_ARCH["$base_arch"]=1
      fi
    done
    if (( _rb_hit == 1 )); then
      _rb_arch_files+=("$_rb_f")
    elif [[ ! "${_rb_base,,}" =~ gfx[0-9] ]]; then
      _rb_common_files+=("$_rb_f")
    fi
  done < <(find -L "$_rb_src" -maxdepth 1 -type f -print0)
  for raw_arch in "${TARGET_ARCHES[@]}"; do
    base_arch="${raw_arch%%:*}"
    [[ -n "$base_arch" ]] || continue
    if [[ -d "$_rb_src/$base_arch" ]]; then
      _rb_matched_dirs+=("$base_arch")
      _RB_SEEN_ARCH["$base_arch"]=1
    fi
  done
  if [[ "${#_rb_arch_files[@]}" -gt 0 || "${#_rb_matched_dirs[@]}" -gt 0 ]]; then
    mkdir -p "$_rb_dst"
    if [[ "${#_rb_common_files[@]}" -gt 0 ]]; then
      cp -aL -- "${_rb_common_files[@]}" "$_rb_dst/"
    fi
    if [[ "${#_rb_arch_files[@]}" -gt 0 ]]; then
      cp -aL -- "${_rb_arch_files[@]}" "$_rb_dst/"
    fi
    for base_arch in "${_rb_matched_dirs[@]}"; do
      cp -aL "$_rb_src/$base_arch" "$_rb_dst/$base_arch"
    done
    _rb_missing=()
    for raw_arch in "${TARGET_ARCHES[@]}"; do
      base_arch="${raw_arch%%:*}"
      [[ -n "$base_arch" ]] || continue
      if [[ -z "${_RB_SEEN_ARCH[$base_arch]:-}" ]]; then
        _rb_missing+=("$base_arch")
      fi
    done
    if [[ "${#_rb_missing[@]}" -gt 0 ]]; then
      echo "note: rocblas kernel tables absent in ROCM_ROOT for: ${_rb_missing[*]}." >&2
    fi
    unset _rb_missing
  else
    echo "note: no rocblas kernel library files matched TARGET_ARCHES in $_rb_src; falling back to full copy." >&2
    mkdir -p "$STAGE_DIR/lib/rocblas"
    cp -aL "$_rb_src" "$_rb_dst"
  fi
  unset _rb_src _rb_dst _rb_arch_files _rb_common_files _rb_matched_dirs _RB_SEEN_ARCH _rb_f _rb_base _rb_hit
fi
if [[ -d "$ROCM_ROOT/lib/hipblaslt/library" ]]; then
  _lt_src="$ROCM_ROOT/lib/hipblaslt/library"
  _lt_dst="$STAGE_DIR/lib/hipblaslt/library"
  _lt_matched=()
  _lt_missing=()
  for raw_arch in "${TARGET_ARCHES[@]}"; do
    base_arch="${raw_arch%%:*}"
    [[ -n "$base_arch" ]] || continue
    if [[ -d "$_lt_src/$base_arch" ]]; then
      _lt_matched+=("$base_arch")
    else
      _lt_missing+=("$base_arch")
    fi
  done
  if [[ "${#_lt_matched[@]}" -gt 0 ]]; then
    mkdir -p "$_lt_dst"
    find -L "$_lt_src" -maxdepth 1 -type f -exec cp -aL {} "$_lt_dst/" \;
    for base_arch in "${_lt_matched[@]}"; do
      cp -aL "$_lt_src/$base_arch" "$_lt_dst/$base_arch"
    done
    if [[ "${#_lt_missing[@]}" -gt 0 ]]; then
      echo "note: hipblaslt kernel tables absent in ROCM_ROOT for: ${_lt_missing[*]} (native HIP kernels still embedded)." >&2
    fi
  else
    mkdir -p "$STAGE_DIR/lib/hipblaslt"
    cp -aL "$_lt_src" "$_lt_dst"
  fi
fi

# Bundle BLAS .kpack device code archives for all targeted architectures (ROCm kpack SDKs).
# Only bundle BLAS kpacks actually used by rocBLAS/hipBLASLt (explicitly excluding hiptensor/etc.).
if [[ -d "$ROCM_ROOT/.kpack" ]]; then
  declare -A _KP_COPIED=()
  for raw_arch in "${TARGET_ARCHES[@]}"; do
    base_arch="${raw_arch%%:*}"
    [[ -n "$base_arch" ]] || continue
    shopt -s nullglob
    _kp_matches=("$ROCM_ROOT/.kpack"/*blas*"${base_arch}"*.kpack)
    shopt -u nullglob
    _kp_found=0
    for _kp in "${_kp_matches[@]}"; do
      [[ -f "$_kp" ]] || continue
      _kp_base="$(basename "$_kp")"
      if [[ "${_kp_base,,}" == *hiptensor* ]]; then
        continue
      fi
      if [[ ! "${_kp_base,,}" =~ (^|[^[:alnum:]])${base_arch,,}([^[:alnum:]]|$) ]]; then
        continue
      fi
      _kp_found=1
      if [[ -z "${_KP_COPIED[$_kp_base]:-}" ]]; then
        mkdir -p "$STAGE_DIR/.kpack"
        cp -L "$_kp" "$STAGE_DIR/.kpack/$_kp_base"
        _KP_COPIED["$_kp_base"]=1
      fi
    done
    if (( _kp_found == 0 )); then
      echo "note: no BLAS .kpack archive found in $ROCM_ROOT/.kpack for $base_arch." >&2
    fi
  done
  unset _KP_COPIED _kp_matches _kp_found _kp _kp_base
fi

# Write shared runtime environment resolver used by wrapper scripts (supports single-arch,
# multi-arch, APU iGPU + dGPU filtering, and heterogeneous mixed-GPU RDNA3+RDNA4 hosts).
cat > "$STAGE_DIR/lib/resolve_rocm_env.sh" << 'EOF'
# Sourced by launcher scripts to configure LD_LIBRARY_PATH, safe sysfs-first GPU
# selection, and Tensile library paths cleanly for single-arch (gfx1100 / gfx1200 /
# gfx1201), multi-arch, and mixed-GPU (e.g., APU iGPU + dGPU or RDNA3 + RDNA4) hosts.
export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCBLAS_TENSILE_LIBPATH="${ROCBLAS_TENSILE_LIBPATH:-$ROOT/lib/rocblas/library}"

# Pure-bash Linux KFD sysfs scan BEFORE any ROCm/HSA binary runs.
# Skips unsupported APU iGPUs (e.g., gfx1035/gfx1036) automatically unless the caller
# explicitly specified --gpu/--devices/--list-gpus or ROCR/HIP_VISIBLE_DEVICES.
_g4_kfd_nodes_root="${G4_KFD_NODES_ROOT:-/sys/class/kfd/kfd/topology/nodes}"
_g4_drm_root="${G4_DRM_ROOT:-}"
if [[ -z "$_g4_drm_root" && "$_g4_kfd_nodes_root" == "/sys/class/kfd/kfd/topology/nodes" ]]; then
  _g4_drm_root="/sys/class/drm"
fi

_g4_explicit_gpu=0
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" || -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  _g4_explicit_gpu=1
else
  for _g4_arg in ${1+"$@"}; do
    case "$_g4_arg" in
      --gpu|--gpu=*|--devices|--devices=*|--list-gpus)
        _g4_explicit_gpu=1
        break
        ;;
    esac
  done
fi

_g4_sysfs_ok=0
_g4_gpu_idx=0
_g4_supported_count=0
_g4_unsupported_count=0
_g4_best_gpu_idx=""
_g4_best_gpu_vram=0
_g4_supported_arches=()
_g4_all_arches=()

if [[ -d "$_g4_kfd_nodes_root" ]]; then
  _g4_node_ids=()
  for _g4_nd in "$_g4_kfd_nodes_root"/*; do
    if [[ ! -d "$_g4_nd" ]]; then
      continue
    fi
    _g4_base="${_g4_nd##*/}"
    if [[ "$_g4_base" =~ ^[0-9]+$ ]]; then
      _g4_node_ids+=("$_g4_base")
    fi
  done
  _g4_n="${#_g4_node_ids[@]}"
  for (( _g4_i = 1; _g4_i < _g4_n; _g4_i = _g4_i + 1 )); do
    _g4_key="${_g4_node_ids[_g4_i]}"
    _g4_j=$(( _g4_i - 1 ))
    while (( _g4_j >= 0 && _g4_node_ids[_g4_j] > _g4_key )); do
      _g4_node_ids[$(( _g4_j + 1 ))]="${_g4_node_ids[_g4_j]}"
      _g4_j=$(( _g4_j - 1 ))
    done
    _g4_node_ids[$(( _g4_j + 1 ))]="$_g4_key"
  done
  _g4_sysfs_ok=1
  for _g4_nid in ${_g4_node_ids[@]+"${_g4_node_ids[@]}"}; do
    _g4_props="$_g4_kfd_nodes_root/$_g4_nid/properties"
    if [[ ! -r "$_g4_props" ]]; then
      continue
    fi
    _g4_simd=0
    _g4_gfx=0
    _g4_cpus=0
    _g4_drm_minor=0
    while read -r _g4_pk _g4_pv _g4_rest; do
      case "$_g4_pk" in
        simd_count) _g4_simd="${_g4_pv:-0}" ;;
        gfx_target_version) _g4_gfx="${_g4_pv:-0}" ;;
        cpu_cores_count) _g4_cpus="${_g4_pv:-0}" ;;
        drm_render_minor) _g4_drm_minor="${_g4_pv:-0}" ;;
      esac
    done < "$_g4_props"
    if (( _g4_simd <= 0 || _g4_gfx <= 0 )); then
      continue
    fi

    _g4_vram=0
    if [[ -d "$_g4_kfd_nodes_root/$_g4_nid/mem_banks" ]]; then
      for _g4_mb in "$_g4_kfd_nodes_root/$_g4_nid"/mem_banks/*/properties; do
        if [[ ! -r "$_g4_mb" ]]; then
          continue
        fi
        _g4_ht=0
        _g4_sz=0
        while read -r _g4_mk _g4_mv _g4_mrest; do
          case "$_g4_mk" in
            heap_type) _g4_ht="${_g4_mv:-0}" ;;
            size_in_bytes) _g4_sz="${_g4_mv:-0}" ;;
          esac
        done < "$_g4_mb"
        if (( _g4_ht == 1 || _g4_ht == 2 )); then
          _g4_vram=$(( _g4_vram + _g4_sz ))
        fi
      done
    fi
    if (( _g4_vram == 0 && _g4_drm_minor > 0 )) && [[ -n "$_g4_drm_root" ]]; then
      _g4_drm_file="$_g4_drm_root/renderD$_g4_drm_minor/device/mem_info_vram_total"
      if [[ -r "$_g4_drm_file" ]]; then
        _g4_drm_val=""
        read -r _g4_drm_val < "$_g4_drm_file" || true
        if [[ "$_g4_drm_val" =~ ^[0-9]+$ ]]; then
          _g4_vram="$_g4_drm_val"
        fi
      fi
    fi

    _g4_seen_all=0
    for _g4_a in ${_g4_all_arches[@]+"${_g4_all_arches[@]}"}; do
      if [[ "$_g4_a" == "$_g4_gfx" ]]; then
        _g4_seen_all=1
        break
      fi
    done
    if (( _g4_seen_all == 0 )); then
      _g4_all_arches+=("$_g4_gfx")
    fi

    _g4_is_supported=0
    case "$_g4_gfx" in
      110000|120000|120001)
        if (( _g4_cpus == 0 && _g4_vram > 0 )); then
          _g4_is_supported=1
        fi
        ;;
    esac

    if (( _g4_is_supported == 1 )); then
      _g4_supported_count=$(( _g4_supported_count + 1 ))
      if [[ -z "$_g4_best_gpu_idx" ]] || (( _g4_vram > _g4_best_gpu_vram )); then
        _g4_best_gpu_idx="$_g4_gpu_idx"
        _g4_best_gpu_vram="$_g4_vram"
      fi
      _g4_seen_sup=0
      for _g4_a in ${_g4_supported_arches[@]+"${_g4_supported_arches[@]}"}; do
        if [[ "$_g4_a" == "$_g4_gfx" ]]; then
          _g4_seen_sup=1
          break
        fi
      done
      if (( _g4_seen_sup == 0 )); then
        _g4_supported_arches+=("$_g4_gfx")
      fi
    else
      _g4_unsupported_count=$(( _g4_unsupported_count + 1 ))
    fi

    _g4_gpu_idx=$(( _g4_gpu_idx + 1 ))
  done
fi

if (( _g4_explicit_gpu == 0 && _g4_supported_count > 0 && _g4_unsupported_count > 0 )) && [[ -n "$_g4_best_gpu_idx" ]]; then
  export ROCR_VISIBLE_DEVICES="$_g4_best_gpu_idx"
fi

if [[ -z "${HIPBLASLT_TENSILE_LIBPATH:-}" ]]; then
  _lt_root="$ROOT/lib/hipblaslt/library"
  _arch_dirs=()
  if [[ -d "$_lt_root" ]]; then
    for _d in "$_lt_root"/gfx*; do
      if [[ -d "$_d" ]]; then
        _arch_dirs+=("$_d")
      fi
    done
  fi
  if [[ "${#_arch_dirs[@]}" -gt 1 ]]; then
    # Multi-arch bundle: keep root path so heterogeneous RDNA3+RDNA4 hosts resolve each
    # GPU's Tensile library independently instead of locking to a single arch subdir.
    export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
  elif [[ "${#_arch_dirs[@]}" -eq 1 ]]; then
    _distinct_count=0
    if (( _g4_sysfs_ok == 1 && _g4_gpu_idx > 0 )); then
      # Prefer KFD sysfs distinct-arch detection to avoid invoking g4_device_probe / HSA init.
      if (( _g4_supported_count > 0 )); then
        _distinct_count="${#_g4_supported_arches[@]}"
      else
        _distinct_count="${#_g4_all_arches[@]}"
      fi
    elif [[ -x "$ROOT/g4_device_probe" ]]; then
      _distinct_arches=()
      if command -v timeout >/dev/null 2>&1; then
        _probe_out="$(timeout 3 "$ROOT/g4_device_probe" 2>/dev/null || true)"
      else
        _probe_out="$("$ROOT/g4_device_probe" 2>/dev/null || true)"
      fi
      while [[ "$_probe_out" =~ \"gfx_target\":\"([^\":]+) ]]; do
        _arch="${BASH_REMATCH[1]}"
        _probe_out="${_probe_out#*"${BASH_REMATCH[0]}"}"
        _seen=0
        for _a in ${_distinct_arches[@]+"${_distinct_arches[@]}"}; do
          if [[ "$_a" == "$_arch" ]]; then
            _seen=1
            break
          fi
        done
        if (( _seen == 0 )); then
          _distinct_arches+=("$_arch")
        fi
      done
      _distinct_count="${#_distinct_arches[@]}"
      unset _distinct_arches _probe_out _arch _seen _a
    fi
    if (( _distinct_count > 1 )); then
      export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
    else
      export HIPBLASLT_TENSILE_LIBPATH="${_arch_dirs[0]}"
    fi
    unset _distinct_count
  else
    export HIPBLASLT_TENSILE_LIBPATH="$_lt_root"
  fi
  unset _lt_root _arch_dirs _d
fi

unset _g4_kfd_nodes_root _g4_drm_root _g4_explicit_gpu _g4_arg _g4_sysfs_ok \
      _g4_gpu_idx _g4_supported_count _g4_unsupported_count _g4_best_gpu_idx \
      _g4_best_gpu_vram _g4_supported_arches _g4_all_arches _g4_node_ids \
      _g4_nd _g4_base _g4_n _g4_i _g4_key _g4_j _g4_nid _g4_props \
      _g4_simd _g4_gfx _g4_cpus _g4_drm_minor _g4_pk _g4_pv _g4_rest \
      _g4_vram _g4_mb _g4_ht _g4_sz _g4_mk _g4_mv _g4_mrest \
      _g4_drm_file _g4_drm_val _g4_seen_all _g4_a _g4_is_supported _g4_seen_sup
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
source "$ROOT/lib/resolve_rocm_env.sh" ${1+"$@"}

if [[ $# -ge 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  cat << 'USAGE'
Usage: ./run_gemma4.sh [model_path_or_name] [extra g4_infer args...]
Supports Gemma 4 26B-A4B / 31B and Qwen4-35B-A3B GGUF checkpoints.

GPU selection (automatic sysfs-first skips unsupported APU iGPUs):
  --gpu <auto|N>               Select AMD GPU by KFD index N or auto (largest-VRAM supported dGPU)
  --devices <0,1,...>          Explicit GPU index list (multi-GPU prints topology and fails closed)
  --list-gpus                  List AMD GPUs via Linux KFD sysfs (no HIP/HSA init) and exit

Model & projector discovery:
  Place .gguf checkpoints in ./model (keep all shards of a split GGUF together) and optional
  Gemma 4 / Qwen4 vision projectors in ./mmproj.
  Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in ./model.
  --list-models                List discovered models in model/ and projectors in mmproj/
  --model-dir <DIR>            Override model directory (env: G4_MODEL_DIR)
  --mmproj-dir <DIR>           Override mmproj directory (env: G4_MMPROJ_DIR)

Speed, LoRA & MTP speculative modes (default: lossless skip0 prefill + two_pass verify):
  --fast | --no-fast           Unified fast mode (env: G4_FAST=1): enables ULTRA_FAST prefill
                               and, when --mtp-model is attached, fast_fp16 verify + fastest MTP schedule
  --mtp-model <path|name|auto> Opt-in Gemma 4 26B/31B MTP assistant GGUF (omitted = +0 B VRAM)
  --lora <path> [--lora-scale F]  Optional Qwen4-35B GGUF LoRA adapter
  --ple-cache-mib <N>          Qwen4 Layer-1 PLE host RAM cache in MiB (0 = direct NVMe streaming)
  G4_ULTRA_FAST=1              Ultra-fast skip3 1-pass prefill mode
  G4_FP16_PREFILL_FAST_WMMA=0  0-bit exact FP32 prefill mode

Sampling & tool parsing (default: non-greedy --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05):
  --greedy                     Deterministic exact argmax decoding
  --tools-json <path>          OpenAI tool schema JSON for chat tool-call parsing

KV cache quantization, transform, paged pool & hybrid offload:
  --kv-k-format <f16|q8_0|q4_0> --kv-v-format <f16|q8_0|q4_0>
  --kv-transform <none|hadamard|bms|hadamard_bms>
  --paged-kv --kv-pool-tokens <N|auto>
  --auto-offload | --no-auto-offload  --elastic-offload | --no-elastic-offload
  --offload-experts-per-layer <N> --vram-budget-mib <N> --vram-reserve-mib <N>

Opt-in multimodal still-image vision (omitted = strictly text-only, +0 B VRAM):
  --mmproj <path|name|auto> --image <path>
  --vision <resident|dynamic>  dynamic pins weights in host RAM and borrows up to 1.55 GiB on demand
  --vision-max-tokens <N>      Gemma 4: 70|140|280|560|1120 (def 280); Qwen4: 16..4096 (def 576)
  --vision-batch-tokens <auto|N>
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
source "$ROOT/lib/resolve_rocm_env.sh" ${1+"$@"}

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
source "$ROOT/lib/resolve_rocm_env.sh" ${1+"$@"}

if [[ $# -ge 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
  cat << 'USAGE'
Usage: ./serve_gemma4.sh [model_path_or_name] [extra failnot-server args...]
Supports Gemma 4 26B-A4B / 31B and Qwen4-35B-A3B GGUF checkpoints.

GPU selection (automatic sysfs-first skips unsupported APU iGPUs):
  --gpu <auto|N>               Select AMD GPU by KFD index N or auto (largest-VRAM supported dGPU)
  --devices <0,1,...>          Explicit GPU index list (multi-GPU prints topology and fails closed)
  --list-gpus                  List AMD GPUs via Linux KFD sysfs (no HIP/HSA init) and exit

Model & projector discovery:
  Place .gguf checkpoints in ./model (keep all shards of a split GGUF together) and optional
  Gemma 4 / Qwen4 vision projectors in ./mmproj.
  Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in ./model.
  --list-models                List discovered models in model/ and projectors in mmproj/
  --model-dir <DIR>            Override model directory (env: G4_MODEL_DIR)
  --mmproj-dir <DIR>           Override mmproj directory (env: G4_MMPROJ_DIR)

Default: OpenAI-compatible HTTP/SSE server on http://127.0.0.1:8080
  --host 127.0.0.1 --port 8080
  --fast | --no-fast           Unified fast mode (env: G4_FAST=1; opt-in --mtp-model stays explicit)
  --mtp-model <path|name|auto> Opt-in Gemma 4 26B/31B MTP assistant GGUF
  --lora <path> [--lora-scale F]  Optional Qwen4-35B GGUF LoRA adapter
  --ple-cache-mib <N>          Qwen4 Layer-1 PLE host RAM cache in MiB (0 = direct NVMe streaming)
  --sessions 4 --context 200000 --paged-kv --kv-pool-tokens <N|auto>
  --kv-k-format <f16|q8_0|q4_0> --kv-v-format <f16|q8_0|q4_0>
  --kv-transform <none|hadamard|bms|hadamard_bms>
  --auto-offload | --no-auto-offload  --elastic-offload | --no-elastic-offload
  --offload-experts-per-layer <N> --vram-budget-mib <N> --vram-reserve-mib <N>
  --prefix-cache | --no-prefix-cache | --shared-prefix-cache
  --mmproj <path|name|auto> [--vision <resident|dynamic>] [--vision-max-tokens <N>]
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

echo "Verifying self-contained runtime linkage and executable startup..."
verify_ldd() {
  local target="$1"
  local _ldd_out
  _ldd_out="$(env -i PATH=/usr/bin:/bin ldd "$target" 2>&1)"
  if grep -q "not found" <<< "$_ldd_out"; then
    echo "error: unresolved shared library in $target:" >&2
    grep "not found" <<< "$_ldd_out" >&2
    exit 1
  fi
  if grep -Fq "$ROCM_ROOT/" <<< "$_ldd_out"; then
    echo "error: $target still references build-host ROCM_ROOT ($ROCM_ROOT):" >&2
    grep -F "$ROCM_ROOT/" <<< "$_ldd_out" >&2
    exit 1
  fi
}
verify_ldd "$STAGE_DIR/lib/libfailnot_engine.so"
for b in "${BINS[@]}"; do
  verify_ldd "$STAGE_DIR/$b"
  env -i PATH=/usr/bin:/bin HOME="${HOME:-/tmp}" "$STAGE_DIR/$b" --help >/dev/null
done
env -i PATH=/usr/bin:/bin HOME="${HOME:-/tmp}" "$STAGE_DIR/run_gemma4.sh" --help >/dev/null
env -i PATH=/usr/bin:/bin HOME="${HOME:-/tmp}" "$STAGE_DIR/serve_gemma4.sh" --help >/dev/null
echo "Self-contained ldd + --help checks passed for libfailnot_engine.so and all ${#BINS[@]} binaries."

if [[ "${G4_SKIP_TAR:-0}" == "1" ]]; then
  echo "G4_SKIP_TAR=1; portable bundle staged at $STAGE_DIR."
  exit 0
fi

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
