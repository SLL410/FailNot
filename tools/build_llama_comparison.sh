#!/usr/bin/env bash
# Build the standalone comparison; never build or invoke GPU workloads here.
set -euo pipefail
source /opt/gemma4-rocm10.2/env.sh
comparison_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
comparison_upstream=/tmp/g4-llama-upstream
comparison_llama_build=/tmp/g4-llama-build
comparison_native_build="${G4_NATIVE_BUILD_DIR:-$comparison_root/build}"
comparison_output="${1:-$comparison_native_build/g4_llama_comparison_bench}"
comparison_pin=054a1babf3f57074b0f63f415fc34bdf13435a64
[[ $# -le 1 ]] || { printf 'Usage: %s [output-binary]\n' "$0" >&2; exit 2; }
[[ "$(git -C "$comparison_upstream" rev-parse HEAD)" == "$comparison_pin" ]] || {
    printf '%s\n' 'Upstream revision mismatch' >&2; exit 1;
}
git -C "$comparison_upstream" diff --quiet HEAD -- include src ggml
[[ -f "$comparison_llama_build/bin/libllama.so" ]]
[[ -f "$comparison_native_build/libg4_tokenizer.a" && -f "$comparison_native_build/libg4_core.a" ]]
rg -q '^GGML_HIP:BOOL=ON$' "$comparison_llama_build/CMakeCache.txt"
rg -q '^CMAKE_HIP_ARCHITECTURES:[^=]+=gfx1100$' "$comparison_llama_build/CMakeCache.txt"
rg -q 'LLAMA_COMMIT = "054a1ba";' "$comparison_llama_build/common/build-info.cpp"
comparison_library_sha="$(sha256sum -- "$comparison_llama_build/bin/libllama.so")"
comparison_library_sha="${comparison_library_sha%% *}"
"${CXX:-c++}" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Wno-deprecated-declarations \
    "-DG4_LLAMA_LIBRARY_SHA256=\"$comparison_library_sha\"" \
    -I"$comparison_root/include" -I"$comparison_upstream/include" -I"$comparison_upstream/ggml/include" \
    "$comparison_root/tools/llama_comparison_bench.cpp" \
    "$comparison_native_build/libg4_tokenizer.a" "$comparison_native_build/libg4_core.a" \
    -L"$comparison_llama_build/bin" -lllama -lggml -lggml-base -ldl -pthread \
    -Wl,-rpath,"$comparison_llama_build/bin" -Wl,-rpath,"$ROCM_HOME/lib" \
    -Wl,-rpath-link,"$ROCM_HOME/lib" -o "$comparison_output"
printf 'Built %s\nUpstream %s\nlibllama SHA256 %s\nGPU execution: NOT_RUN\n' \
    "$comparison_output" "$comparison_pin" "$comparison_library_sha"
