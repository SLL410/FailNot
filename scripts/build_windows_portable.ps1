param(
    [string]$HipPath = "",
    [string]$BuildDir = "build-win64",
    [string]$DistDir = "dist\gemma4-26b-a4b-win64-portable",
    [string]$ZipPath = "dist\gemma4-26b-a4b-win64-portable.zip",
    [string]$HipArch = "gfx1100",
    [switch]$SkipZip
)

$ErrorActionPreference = "Stop"

function Resolve-HipRoot {
    param([string]$Requested)
    if ($Requested) {
        if (-not (Test-Path -LiteralPath $Requested -PathType Container)) {
            throw "AMD HIP SDK directory does not exist: $Requested"
        }
        return (Resolve-Path -LiteralPath $Requested).Path
    }
    foreach ($envVar in @($env:HIP_PATH, $env:ROCM_PATH)) {
        if ($envVar -and (Test-Path $envVar)) { return (Resolve-Path $envVar).Path }
    }
    $candidates = Get-ChildItem -Path "C:\Program Files\AMD\ROCm" -Directory -ErrorAction SilentlyContinue |
                  Sort-Object Name -Descending
    if ($candidates) { return $candidates[0].FullName }
    throw "AMD HIP SDK / ROCm for Windows not found. Install AMD HIP SDK or pass -HipPath <path>."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$HipRoot = Resolve-HipRoot -Requested $HipPath
Write-Host "Using AMD HIP SDK: $HipRoot"

$ClangExe = @(
    (Join-Path $HipRoot "bin\clang++.exe"),
    (Join-Path $HipRoot "lib\llvm\bin\clang++.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $ClangExe) {
    throw "clang++.exe not found under $HipRoot\bin or $HipRoot\lib\llvm\bin"
}

$env:HIP_PATH = $HipRoot
$env:ROCM_PATH = $HipRoot
$env:HIP_PLATFORM = "amd"
$DeviceLibPath = Join-Path $HipRoot "lib\llvm\amdgcn\bitcode"
if (Test-Path -LiteralPath $DeviceLibPath -PathType Container) {
    $env:HIP_DEVICE_LIB_PATH = $DeviceLibPath
}
$env:PATH = "$(Join-Path $HipRoot 'bin');$(Join-Path $HipRoot 'lib\llvm\bin');$env:PATH"

$BuildPath = Join-Path $RepoRoot $BuildDir
$DistPath = Join-Path $RepoRoot $DistDir
$ZipFullPath = Join-Path $RepoRoot $ZipPath

if (-not (Get-Command rc.exe -ErrorAction SilentlyContinue)) {
    throw "Windows SDK resource compiler (rc.exe) was not found. Run this script in an x64 Developer PowerShell for Visual Studio."
}

$CMakeHipRoot = $HipRoot.Replace('\', '/')
Write-Host "Configuring CMake in $BuildPath (HIP arch: $HipArch)..."
& cmake -S $RepoRoot -B $BuildPath -G Ninja `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_CXX_COMPILER=$ClangExe" `
    "-DCMAKE_HIP_COMPILER=$ClangExe" `
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$CMakeHipRoot" `
    "-DCMAKE_PREFIX_PATH=$CMakeHipRoot" `
    "-DCMAKE_HIP_ARCHITECTURES=$HipArch" `
    "-DG4_ENABLE_HIP=ON" `
    "-DBUILD_TESTING=OFF"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

Write-Host "Building portable executables..."
& cmake --build $BuildPath --target g4_infer failnot-server g4_engine_bench g4_inspect g4_device_probe
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

if (Test-Path $DistPath) { Remove-Item -Recurse -Force $DistPath }
New-Item -ItemType Directory -Force -Path $DistPath | Out-Null

# 1. Copy compiled executables
foreach ($exe in @("g4_infer.exe", "failnot-server.exe", "g4_engine_bench.exe", "g4_inspect.exe", "g4_device_probe.exe")) {
    $src = Join-Path $BuildPath $exe
    if (Test-Path $src) { Copy-Item $src $DistPath -Force }
}

# 2. Bundle ROCm / HIP / rocBLAS / hipBLASLt runtime DLLs
$DllPatterns = @(
    "amdhip64*.dll",
    "hiprtc*.dll",
    "rocblas*.dll",
    "libhipblaslt*.dll",
    "hipblas*.dll",
    "libtensilelite-host.dll",
    "origami.dll",
    "rocm_kpack.dll",
    "amd_comgr*.dll",
    "roctx*.dll",
    "libomp*.dll"
)
$HipBin = Join-Path $HipRoot "bin"
foreach ($pat in $DllPatterns) {
    Get-ChildItem -Path $HipBin -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item $_.FullName $DistPath -Force
    }
}

# 3. Bundle Tensile / hipBLASLt kernel library tables required at runtime
foreach ($libRel in @("bin\rocblas\library", "bin\hipblaslt\library", "lib\rocblas\library", "lib\hipblaslt\library")) {
    $srcLib = Join-Path $HipRoot $libRel
    if (Test-Path $srcLib) {
        $subName = ($libRel -split "\\")[-2]
        $dstLib = Join-Path $DistPath "$subName\library"
        if (-not (Test-Path $dstLib)) {
            Write-Host "Bundling $subName kernel library ($srcLib)..."
            New-Item -ItemType Directory -Force -Path (Split-Path $dstLib) | Out-Null
            Copy-Item -Recurse -Force $srcLib $dstLib
        }
    }
}

# 4. Copy portable launchers and docs
Copy-Item (Join-Path $RepoRoot "scripts\run_gemma4.bat") $DistPath -Force
Copy-Item (Join-Path $RepoRoot "scripts\serve_gemma4.bat") $DistPath -Force
Copy-Item (Join-Path $RepoRoot "scripts\bench_gemma4.bat") $DistPath -Force
foreach ($doc in @("README.md", "README.ko.md", "README.ja.md", "README.zh-CN.md")) {
    $srcDoc = Join-Path $RepoRoot $doc
    if (Test-Path $srcDoc) { Copy-Item $srcDoc $DistPath -Force }
}
foreach ($library in @("rocblas", "hipblaslt")) {
    $license = Join-Path $HipRoot "share\doc\$library\LICENSE.md"
    if (Test-Path -LiteralPath $license -PathType Leaf) {
        Copy-Item -LiteralPath $license -Destination (Join-Path $DistPath "LICENSE.$library.md")
    }
}
$PvLicense = Join-Path $RepoRoot "src\blas_local_pv\LICENSE"
if (Test-Path $PvLicense) { Copy-Item $PvLicense (Join-Path $DistPath "LICENSE.blas_local_pv.txt") -Force }

Write-Host "Portable bundle created at: $DistPath"
if (-not $SkipZip) {
    $zipDir = Split-Path $ZipFullPath
    if (-not (Test-Path $zipDir)) { New-Item -ItemType Directory -Force -Path $zipDir | Out-Null }
    if (Test-Path $ZipFullPath) { Remove-Item -Force $ZipFullPath }
    Write-Host "Compressing portable archive to: $ZipFullPath ..."
    Compress-Archive -Path "$DistPath\*" -DestinationPath $ZipFullPath -CompressionLevel Optimal
    Write-Host "Done: $ZipFullPath"
}
