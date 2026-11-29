@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"
if exist "%ROOT%hipblaslt\library\gfx1100" set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library\gfx1100"

if "%~1"=="" (
    echo Usage: bench_gemma4.bat ^<path\to\model.gguf^> [extra g4_engine_bench args...]
    echo.
    echo Prefill modes ^(default: skip0^):
    echo   set G4_ULTRA_FAST=1              ^(ultra-fast skip3 mode^)
    echo   set G4_FP16_PREFILL_FAST_WMMA=0  ^(0-bit exact FP32 mode^)
    echo.
    echo Sampling modes ^(default: non-greedy --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05^):
    echo   --greedy                         ^(deterministic exact argmax decoding^)
    echo.
    echo Independent K/V KV-cache quantization ^(default: --kv-format f16, max context 262144^):
    echo   --kv-k-format ^<f16^|q8_0^|q4_0^> --kv-v-format ^<f16^|q8_0^|q4_0^>
    echo.
    echo Device paged global KV cache ^(shared 64-token pages across sessions^):
    echo   --paged-kv --kv-pool-tokens ^<N^|auto^>
    exit /b 1
)

"%ROOT%g4_engine_bench.exe" ^
    --concurrency 1 --context 16384 --kv-format f16 --backend packed4 ^
    --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 ^
    --fast-attention --tiled-prefill-attention --decode-graph ^
    --execution batched_decode --local-attention-splits 32 --global-attention-splits 32 ^
    --prompt-tokens 5000 --generated-tokens 64 --warmup 1 --repetitions 1 ^
    --diagnostic win64_portable --model %*
