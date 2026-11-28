# Gemma 4 26B-A4B Native HIP Engine — Windows Portable Port

This branch (`gemma4-26b-a4b-windows`) adds native Windows 64-bit support and a self-contained portable ZIP packager on top of `gemma4-26b-a4b`.

## What Was Ported for Windows

- **Memory-mapped GGUF loader (`src/gguf.cpp`)**: Win32 `CreateFileW` / `GetFileSizeEx` / `CreateFileMappingW` / `MapViewOfFile` supporting >15 GB GGUF checkpoints without POSIX `mmap`.
- **Self-contained SHA-256 (`tools/engine_bench.cpp`)**: Pure C++20 FIPS-180-4 streaming SHA-256 on Windows (no `fork`/`sha256sum` subprocess dependency).
- **Cross-platform tests (`tests/*.cpp`)**: Win32 `_getpid()` and `std::filesystem::temp_directory_path()` guards.
- **CMake & Windows Portable Packager (`CMakeLists.txt`, `scripts/build_windows_portable.ps1`)**: Builds `g4_infer.exe`, `g4_engine_bench.exe`, `g4_inspect.exe`, and `g4_device_probe.exe` against AMD HIP SDK for Windows, bundles required HIP/rocBLAS/hipBLASLt DLLs and Tensile kernel libraries, and creates `dist/gemma4-26b-a4b-win64-portable.zip`.
- **GitHub Actions Builder (`.github/workflows/build-windows-portable.yml`)**: Builds and uploads `gemma4-26b-a4b-win64-portable.zip` on a `windows-latest` runner.

## Requirements (Windows 10/11 x64)

- **Runtime (Portable ZIP)**:
  - AMD Radeon RX 7900 XTX (`gfx1100`) with up-to-date AMD Software: Adrenalin Edition driver
  - Visual C++ 2022 Redistributable (x64)
  - Your local `gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf` checkpoint
- **Building Locally**:
  - AMD HIP SDK / ROCm for Windows (with `clang++`, `ld.lld`, `rocBLAS`, `hipBLASLt`)
  - CMake >= 3.25, Ninja, Python 3

## Build a Compiled Portable ZIP Locally on Windows

Open PowerShell in the repository root:

```powershell
.\scripts\build_windows_portable.ps1
# Or specify an explicit HIP SDK directory:
.\scripts\build_windows_portable.ps1 -HipPath "C:\Program Files\AMD\ROCm\6.4"
```

Output:
- Portable folder: `dist\gemma4-26b-a4b-win64-portable\`
- Portable archive: `dist\gemma4-26b-a4b-win64-portable.zip`

## Run the Portable Bundle

Extract `gemma4-26b-a4b-win64-portable.zip` anywhere and run:

```bat
run_gemma4.bat C:\path\to\gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf --prompt "Hello" --generate 128
```

### Prefill Precision / Speed Modes

- **0-bit exact FP32 prefill**: `set G4_FP16_PREFILL_FAST_WMMA=0`
- **Full 2-pass Fast WMMA (default in `run_gemma4.bat`)**: `set G4_FP16_PREFILL_FAST_WMMA=1` and `set G4_FAST_WMMA_SKIP_LO=0`
- **MoE 1-pass `hi` Fast WMMA**: `set G4_FAST_WMMA_SKIP_LO=2`
- **Dense + MoE 1-pass `hi` Max Speed**: `set G4_FAST_WMMA_SKIP_LO=3`

> **Verification Status**: All C++20/HIP changes in this branch were compiled and verified with `ctest` (25/25 PASS) on Linux ROCm 10.2. Native Windows binary build and execution on Windows AMD HIP SDK are `NOT_RUN` on this Linux host and must be executed on Windows or via the included GitHub Actions workflow.
