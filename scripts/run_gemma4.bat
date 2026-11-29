@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"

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
    exit /b 1
)

set "MODEL=%~1"
shift

"%ROOT%g4_infer.exe" --model "%MODEL%" ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph %*
