#!/usr/bin/env bash
set -euo pipefail
module_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="${1:?Usage: bash build.sh OUTPUT_DIRECTORY}"
source /opt/gemma4-rocm10.2/env.sh
mkdir -p -- "$output_dir"
python3 "$module_dir/specialize.py" "$output_dir/pv.s"
clang -target amdgcn-amd-amdhsa -mcpu=gfx1100 -c "$output_dir/pv.s" -o "$output_dir/pv.o"
ld.lld -shared "$output_dir/pv.o" -o "$output_dir/pv.hsaco"
sha256sum "$module_dir/kernel8_batched_gmem.s" "$output_dir/pv.hsaco"
