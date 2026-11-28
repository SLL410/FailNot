@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"

if "%~1"=="" (
    echo Usage: bench_gemma4.bat ^<path\to\model.gguf^> [extra g4_engine_bench args...]
    exit /b 1
)

if not defined G4_FP16_PREFILL_FAST_WMMA set "G4_FP16_PREFILL_FAST_WMMA=1"
if not defined G4_FAST_WMMA_SKIP_LO set "G4_FAST_WMMA_SKIP_LO=0"

set "MODEL=%~1"
shift

"%ROOT%g4_engine_bench.exe" --model "%MODEL%" ^
    --concurrency 1 --context 16384 --kv-format f16 --backend packed4 ^
    --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 ^
    --fast-attention --tiled-prefill-attention --decode-graph ^
    --execution batched_decode --local-attention-splits 32 --global-attention-splits 32 ^
    --prompt-tokens 5000 --generated-tokens 64 --warmup 1 --repetitions 1 ^
    --diagnostic win64_portable %*
