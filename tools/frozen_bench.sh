#!/usr/bin/env bash
set -euo pipefail
g4_dry_run=0
if [[ "${1:-}" == --dry-run ]]; then g4_dry_run=1; shift; fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: %s [--dry-run] decode|prefill|combined MODEL [OUTPUT_JSONL]\n' "$0" >&2
    exit 2
fi
g4_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
g4_profile="$1"
g4_model="$2"
g4_runner="${G4_RUNNER:-/opt/gemma4-rocm10.2/run-7900xtx}"
g4_output="${3:-$g4_root/reports/frozen-$g4_profile-$(date -u +%Y%m%dT%H%M%SZ).jsonl}"
g4_common=(--model "$g4_model" --backend packed4 --kv-format f16
    --execution batched_decode --decode-graph --fast-attention --ignore-eos
    --local-attention-splits 32 --global-attention-splits 32
    --native-prefill-chunk 512 --repetitions 5 --warmup 1
    --model-sha256 2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd
    --diagnostic "frozen-$g4_profile" --output "$g4_output")
case "$g4_profile" in
    decode)
        g4_settings=(--concurrency 2 --context 32768 --prompt-tokens 10000
            --generated-tokens 10000 --prefill-chunk 10000 --prefill-backend wmma)
        ;;
    prefill)
        g4_settings=(--concurrency 1 --context 2048 --prompt-tokens 512
            --generated-tokens 128 --prefill-chunk 512 --prefill-backend ggml --prefill-passes 1)
        ;;
    combined)
        g4_settings=(--concurrency 2 --context 32768 --prompt-tokens 10000
            --generated-tokens 10000 --prefill-chunk 10000 --prefill-backend ggml --prefill-passes 1)
        ;;
    *) printf 'Unknown frozen profile: %s\n' "$g4_profile" >&2; exit 2 ;;
esac
g4_command=(flock /tmp/g4-gpu-sprint.lock "$g4_runner" "$g4_root/build/g4_engine_bench"
    "${g4_common[@]}" "${g4_settings[@]}")
if ((g4_dry_run)); then printf '%q ' "${g4_command[@]}"; printf '\n'; exit 0; fi
[[ -f "$g4_model" ]] || { printf 'Model file not found: %s\n' "$g4_model" >&2; exit 2; }
[[ ! -e "$g4_output" ]] || { printf 'Output already exists: %s\n' "$g4_output" >&2; exit 2; }
mkdir -p -- "$(dirname -- "$g4_output")"
exec "${g4_command[@]}"
