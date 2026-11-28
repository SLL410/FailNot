@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"

if "%~1"=="" (
    echo Usage: run_gemma4.bat ^<path\to\model.gguf^> [extra g4_infer args...]
    echo.
    echo Optional environment variables:
    echo   G4_FP16_PREFILL_FAST_WMMA=0  ^(0-bit exact FP32 prefill^)
    echo   G4_FP16_PREFILL_FAST_WMMA=1  ^(default here: fast WMMA, ^>3,500 tok/s^)
    echo   G4_FAST_WMMA_SKIP_LO=0       ^(0=full 2-pass, 2=MoE 1-pass hi, 3=both 1-pass hi^)
    exit /b 1
)

if not defined G4_FP16_PREFILL_FAST_WMMA set "G4_FP16_PREFILL_FAST_WMMA=1"
if not defined G4_FAST_WMMA_SKIP_LO set "G4_FAST_WMMA_SKIP_LO=0"

set "MODEL=%~1"
shift

"%ROOT%g4_infer.exe" --model "%MODEL%" ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph %*
