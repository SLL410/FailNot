#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /opt/gemma4-rocm10.2/env.sh
g4_ggml_revision=054a1babf3f57074b0f63f415fc34bdf13435a64
g4_ggml_source="$PWD/vendor/llama.cpp"
g4_ggml_build="$PWD/build-ggml"
if [[ ! -d "$g4_ggml_source/.git" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$g4_ggml_source"
fi
if ! git -C "$g4_ggml_source" cat-file -e "$g4_ggml_revision^{commit}" 2>/dev/null; then
    git -C "$g4_ggml_source" fetch --depth 1 origin "$g4_ggml_revision"
fi
if [[ -n "$(git -C "$g4_ggml_source" status --porcelain)" ]]; then
    printf '%s\n' 'The upstream checkout contains edits; preserve them before setup.' >&2
    exit 1
fi
git -C "$g4_ggml_source" checkout --detach "$g4_ggml_revision"
cmake -S "$g4_ggml_source" -B "$g4_ggml_build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
    -DCMAKE_HIP_COMPILER="$ROCM_HOME/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_HOME" \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$g4_ggml_build" --target ggml-hip --parallel 6
./tools/build.sh -DG4_GGML_SOURCE_DIR="$g4_ggml_source" -DG4_GGML_BUILD_DIR="$g4_ggml_build"
