@echo off
setlocal
set "ROOT=%~dp0"
set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
if exist "%ROOT%hipblaslt\library\gfx1100" (
    set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library\gfx1100"
) else (
    set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"
)

if "%~1"=="" (
    echo Usage: serve_gemma4.bat ^<path\to\model.gguf^> [extra failnot-server args...]
    echo.
    echo Default: OpenAI-compatible HTTP/SSE server on http://127.0.0.1:8080
    echo   --host 0.0.0.0 --port 8080
    echo   --sessions 4 --context 262144 --paged-kv --kv-pool-tokens 262144
    echo   --thinking ^| --no-thinking ^| --thinking-budget ^<N^>
    echo   --temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0
    exit /b 1
)

set "MODEL=%~1"
shift

"%ROOT%failnot-server.exe" --model "%MODEL%" %*
