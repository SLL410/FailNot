@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"
if exist "%ROOT%hipblaslt\library\gfx1100" set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library\gfx1100"

if "%~1"=="" (
    echo Usage: run_gemma4.bat ^<path\to\model.gguf^> [extra g4_infer args...]
    echo.
    echo Prefill modes ^(default: skip0 full 2-pass + FP16 WMMA attention^):
    echo   set G4_ULTRA_FAST=1              ^(ultra-fast skip3 1-pass hi mode^)
    echo   set G4_FP16_PREFILL_FAST_WMMA=0  ^(0-bit exact FP32 oracle mode^)
    echo.
    echo Sampling modes ^(default: non-greedy --temp 0.3 --top-k 64 --top-p 0.95 --min-p 0.05^):
    echo   --greedy                         ^(deterministic exact argmax decoding^)
    echo   --temp ^<f^> --top-k ^<n^> --top-p ^<f^> --min-p ^<f^> --seed ^<n^>
    echo.
    echo Independent K/V KV-cache quantization ^(default: --kv-format f16, max context 262144^):
    echo   --kv-k-format ^<f16^|q8_0^|q4_0^> --kv-v-format ^<f16^|q8_0^|q4_0^>
    echo   Single 24 GB presets: B=1 256K f16/f16 ^| B=2 256K q8_0/q8_0 ^(or f16/q8_0^) ^| B=4 200K q8_0/q4_0 ^(or q8_0/q8_0^) ^| B=4 256K q4_0/q4_0
    echo.
    echo Device paged global KV cache ^(shared 64-token pages across sessions^):
    echo   --paged-kv --kv-pool-tokens ^<N^|auto^>   ^(e.g. --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144^)
    exit /b 1
)

"%ROOT%g4_infer.exe" ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph --model %*
