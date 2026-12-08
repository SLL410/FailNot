param(
    [string]$HipPath = "",
    [string]$Models = "all",
    [string]$HipArch = "gfx1100",
    [string]$BuildDir = "",
    [string]$DistRoot = "dist",
    [string]$BundleName = "",
    [switch]$DisableLocalPv,
    [switch]$BuildTests,
    [switch]$RunTests,
    [switch]$SkipPackage,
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
    foreach ($envVar in @($env:HIP_PATH, $env:ROCM_PATH, $env:ROCM_HOME)) {
        if ($envVar -and (Test-Path -LiteralPath $envVar -PathType Container)) {
            return (Resolve-Path -LiteralPath $envVar).Path
        }
    }
    $candidates = Get-ChildItem -Path "C:\Program Files\AMD\ROCm" -Directory -ErrorAction SilentlyContinue |
                  Sort-Object Name -Descending
    if ($candidates) { return $candidates[0].FullName }
    throw "AMD HIP SDK / ROCm for Windows not found. Install AMD HIP SDK or pass -HipPath <path>."
}

function Import-VsDevEnvironmentIfNeeded {
    if ((Get-Command rc.exe -ErrorAction SilentlyContinue) -and $env:VCToolsInstallDir) { return }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        throw "Windows SDK resource compiler (rc.exe) was not found and vswhere.exe is unavailable. Run in an x64 Developer PowerShell for Visual Studio."
    }
    $vsInstall = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
    if (-not $vsInstall) {
        $vsInstall = (& $vswhere -latest -products * -property installationPath | Select-Object -First 1)
    }
    if (-not $vsInstall) {
        throw "Visual Studio C++ build tools were not found. Run in an x64 Developer PowerShell for Visual Studio."
    }
    $vcvars = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path -LiteralPath $vcvars -PathType Leaf)) {
        throw "vcvars64.bat not found under $vsInstall"
    }
    Write-Host "Importing Visual Studio x64 environment from $vcvars ..."
    $envLines = & cmd.exe /c "call `"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) { throw "Failed to initialize Visual Studio x64 environment" }
    foreach ($line in $envLines) {
        $idx = $line.IndexOf('=')
        if ($idx -gt 0) {
            $k = $line.Substring(0, $idx)
            $v = $line.Substring($idx + 1)
            [System.Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
    if (-not (Get-Command rc.exe -ErrorAction SilentlyContinue)) {
        throw "rc.exe still not found after initializing Visual Studio environment."
    }
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$HipRoot = Resolve-HipRoot -Requested $HipPath
Write-Host "Using AMD HIP SDK: $HipRoot"

$ClangExe = @(
    (Join-Path $HipRoot "lib\llvm\bin\clang++.exe"),
    (Join-Path $HipRoot "llvm\bin\clang++.exe"),
    (Join-Path $HipRoot "bin\clang++.exe")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1

if (-not $ClangExe) {
    throw "clang++.exe not found under $HipRoot\lib\llvm\bin, $HipRoot\llvm\bin, or $HipRoot\bin"
}

function Find-VcRuntimeDirectory {
    $roots = @()
    if ($env:VCToolsRedistDir) { $roots += $env:VCToolsRedistDir }
    if ($env:VCINSTALLDIR) {
        $vsRedist = Join-Path $env:VCINSTALLDIR "Redist\MSVC"
        $roots += @(Get-ChildItem -LiteralPath $vsRedist -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^\d+(\.\d+){1,3}$' } |
            Sort-Object { [version]$_.Name } -Descending | ForEach-Object FullName)
        $roots += (Join-Path $vsRedist "v143")
    }
    foreach ($root in $roots) {
        $crt = Get-ChildItem -LiteralPath (Join-Path $root "x64") -Filter "Microsoft.VC*.CRT" -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($crt -and (Test-Path -LiteralPath (Join-Path $crt.FullName "vcruntime140.dll"))) {
            return $crt.FullName
        }
    }
    throw "Visual C++ x64 redistributable DLLs were not found in the Visual Studio Build Tools installation."
}

Import-VsDevEnvironmentIfNeeded
$VcRuntimeDir = Find-VcRuntimeDirectory

$Enable26B = "OFF"
$Enable31B = "OFF"
$EnableQwen4 = "OFF"
foreach ($rawItem in ($Models.ToLowerInvariant() -split ',')) {
    $item = $rawItem.Trim()
    if (-not $item) { continue }
    switch ($item) {
        "all" {
            $Enable26B = "ON"
            $Enable31B = "ON"
            $EnableQwen4 = "ON"
        }
        "26b" { $Enable26B = "ON" }
        "31b" { $Enable31B = "ON" }
        "qwen4" { $EnableQwen4 = "ON" }
        default {
            throw "Invalid -Models '$Models' (expected all, 26b, 31b, qwen4, or comma-separated subset)"
        }
    }
}
if ($Enable26B -eq "OFF" -and $Enable31B -eq "OFF" -and $EnableQwen4 -eq "OFF") {
    throw "Invalid -Models '$Models': selected no model engines"
}
if ($Enable26B -eq "ON" -and $Enable31B -eq "ON" -and $EnableQwen4 -eq "ON") {
    $ModelSlug = "all"
} else {
    $slugParts = @()
    if ($Enable26B -eq "ON") { $slugParts += "26b" }
    if ($Enable31B -eq "ON") { $slugParts += "31b" }
    if ($EnableQwen4 -eq "ON") { $slugParts += "qwen4" }
    $ModelSlug = ($slugParts -join '-')
}

$NormalizedArch = $HipArch.Replace(',', ';')
$TargetArches = @($NormalizedArch -split ';' | ForEach-Object { ($_ -split ':')[0].Trim() } | Where-Object { $_ })
if ($TargetArches.Count -eq 0) {
    throw "HipArch must specify at least one GPU target (e.g. gfx1100 or gfx1100;gfx1201)"
}
$ArchSlug = ($TargetArches -join '-')

if (-not $BuildDir) { $BuildDir = "build-win64-portable-$ModelSlug-$ArchSlug" }
if (-not $BundleName) { $BundleName = "failnot-gemma4-$ModelSlug-$ArchSlug-win64-portable" }

$env:HIP_PATH = $HipRoot
$env:ROCM_PATH = $HipRoot
$env:HIP_PLATFORM = "amd"
$DeviceLibPath = Join-Path $HipRoot "lib\llvm\amdgcn\bitcode"
if (Test-Path -LiteralPath $DeviceLibPath -PathType Container) {
    $env:HIP_DEVICE_LIB_PATH = $DeviceLibPath
}
$env:PATH = "$(Join-Path $HipRoot 'bin');$(Join-Path $HipRoot 'lib\llvm\bin');$env:PATH"

$BuildPath = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $RepoRoot $BuildDir }
$DistRootFull = if ([System.IO.Path]::IsPathRooted($DistRoot)) { $DistRoot } else { Join-Path $RepoRoot $DistRoot }
$StagePath = Join-Path $DistRootFull $BundleName
$ZipFullPath = Join-Path $DistRootFull "$BundleName.zip"
$ShaFullPath = "$ZipFullPath.sha256"

$CMakeHipRoot = $HipRoot.Replace('\', '/')
$CMakeClang = $ClangExe.Replace('\', '/')
$EnableLocalPvFlag = if ($DisableLocalPv) { "OFF" } else { "ON" }
$EnableTestsFlag = if ($BuildTests -or $RunTests) { "ON" } else { "OFF" }

Write-Host "Configuring CMake in $BuildPath (Models: $ModelSlug, HIP arch: $NormalizedArch, Tests: $EnableTestsFlag)..."
& cmake -S $RepoRoot -B $BuildPath -G Ninja `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_CXX_COMPILER=$CMakeClang" `
    "-DCMAKE_HIP_COMPILER=$CMakeClang" `
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$CMakeHipRoot" `
    "-DCMAKE_PREFIX_PATH=$CMakeHipRoot" `
    "-DCMAKE_HIP_ARCHITECTURES=$NormalizedArch" `
    "-DG4_ENABLE_HIP=ON" `
    "-DG4_ENABLE_GEMMA4_26B=$Enable26B" `
    "-DG4_ENABLE_GEMMA4_31B=$Enable31B" `
    "-DG4_ENABLE_QWEN4_35B=$EnableQwen4" `
    "-DG4_ENABLE_GFX1100_LOCAL_PV=$EnableLocalPvFlag" `
    "-DBUILD_TESTING=$EnableTestsFlag"
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

if ($BuildTests -or $RunTests) {
    Write-Host "Building all targets (including CTest suites)..."
    & cmake --build $BuildPath
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }
    if ($RunTests) {
        Write-Host "Running CTest suite..."
        & ctest --test-dir $BuildPath --output-on-failure
        if ($LASTEXITCODE -ne 0) { throw "CTest failed" }
    }
} else {
    Write-Host "Building portable engine library and executables..."
    & cmake --build $BuildPath --target failnot_engine g4_infer failnot-server g4_engine_bench g4_inspect g4_device_probe
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }
}

if ($SkipPackage) {
    Write-Host "SkipPackage set; build completed in $BuildPath."
    exit 0
}

if (Test-Path -LiteralPath $StagePath) { Remove-Item -Recurse -Force -LiteralPath $StagePath }
New-Item -ItemType Directory -Force -Path $StagePath | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StagePath "model") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $StagePath "mmproj") | Out-Null
foreach ($sub in @("model\README.md", "mmproj\README.md")) {
    $src = Join-Path $RepoRoot $sub
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $StagePath $sub) -Force
    }
}

# 1. Copy compiled executables and shared engine library
$PortableExecutables = @("g4_infer.exe", "failnot-server.exe", "g4_engine_bench.exe", "g4_inspect.exe", "g4_device_probe.exe")
$PortableEngineDlls = @("failnot_engine.dll")
$CopiedDlls = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($exe in $PortableExecutables) {
    $src = Join-Path $BuildPath $exe
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Expected executable missing: $src"
    }
    Copy-Item -LiteralPath $src -Destination $StagePath -Force
}
foreach ($dll in $PortableEngineDlls) {
    $src = Join-Path $BuildPath $dll
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) {
        throw "Expected shared engine library missing: $src"
    }
    Copy-Item -LiteralPath $src -Destination $StagePath -Force
    [void]$CopiedDlls.Add($dll)
}

# 2. Bundle the app-local Visual C++ and AMD runtimes driven by the actual PE dependency closure.
$HipDllDirs = @(@((Join-Path $HipRoot "bin"), (Split-Path -Parent $ClangExe)) |
    Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } |
    Select-Object -Unique)
# Resolve VC CRT DLLs from the matching VS Build Tools redist first, then AMD/LLVM runtime DLLs.
$RuntimeDllDirs = @(@($VcRuntimeDir) + $HipDllDirs |
    Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } |
    Select-Object -Unique)

# Dynamically-loaded runtime DLLs not listed in static PE import tables:
# - amd_comgr*.dll: loaded via LoadLibrary by amdhip64_7.dll (ExtractFatBinaryUsingCOMGR)
# - *rocm_kpack*.dll: kpack archive loader (also pulled transitively if statically imported)
$DynamicRuntimeDllPatterns = @(
    "amd_comgr*.dll",
    "*rocm_kpack*.dll"
)
foreach ($dir in $HipDllDirs) {
    foreach ($pat in $DynamicRuntimeDllPatterns) {
        Get-ChildItem -LiteralPath $dir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
            if ($CopiedDlls.Add($_.Name)) {
                Copy-Item -LiteralPath $_.FullName -Destination $StagePath -Force
                Write-Host "  [dyn] bundled runtime DLL: $($_.Name)"
            }
        }
    }
}

$DumpbinCmd = Get-Command dumpbin.exe -ErrorAction SilentlyContinue
$ObjdumpExe = @(
    (Join-Path (Split-Path -Parent $ClangExe) "llvm-objdump.exe"),
    (Join-Path $HipRoot "bin\llvm-objdump.exe")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1

function Get-PeImportedDlls {
    param(
        [string]$BinaryPath,
        [string]$DumpbinPath,
        [string]$ObjdumpPath
    )
    $imports = @()
    if ($DumpbinPath) {
        $outLines = & $DumpbinPath /nologo /dependents $BinaryPath 2>$null
        if ($LASTEXITCODE -eq 0) {
            foreach ($ln in $outLines) {
                if ($ln -match '^\s+([A-Za-z0-9_.+-]+\.dll)\s*$') { $imports += $Matches[1] }
            }
            return $imports
        }
    }
    if ($ObjdumpPath) {
        $outLines = & $ObjdumpPath -p $BinaryPath 2>$null
        if ($LASTEXITCODE -eq 0) {
            foreach ($ln in $outLines) {
                if ($ln -match 'DLL Name:\s*([A-Za-z0-9_.+-]+\.dll)\s*$') { $imports += $Matches[1] }
            }
            return $imports
        }
    }
    throw "Failed to inspect PE imports for $BinaryPath using dumpbin/llvm-objdump."
}

if ($DumpbinCmd -or $ObjdumpExe) {
    $DumpbinPath = if ($DumpbinCmd) { $DumpbinCmd.Source } else { "" }
    $ScanQueue = [System.Collections.Generic.Queue[string]]::new()
    $Scanned = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    Get-ChildItem -LiteralPath $StagePath -File | Where-Object { $_.Extension -in @(".exe", ".dll") } | ForEach-Object {
        if ($Scanned.Add($_.Name)) { $ScanQueue.Enqueue($_.FullName) }
    }
    while ($ScanQueue.Count -gt 0) {
        $binFile = $ScanQueue.Dequeue()
        $imports = Get-PeImportedDlls -BinaryPath $binFile -DumpbinPath $DumpbinPath -ObjdumpPath $ObjdumpExe
        foreach ($dep in @($imports)) {
            if (-not $dep) { continue }
            $existing = Join-Path $StagePath $dep
            if (Test-Path -LiteralPath $existing -PathType Leaf) { continue }
            foreach ($dir in $RuntimeDllDirs) {
                $cand = Join-Path $dir $dep
                if (Test-Path -LiteralPath $cand -PathType Leaf) {
                    $actualName = (Get-Item -LiteralPath $cand).Name
                    $dstFile = Join-Path $StagePath $actualName
                    if ($CopiedDlls.Add($actualName)) {
                        Copy-Item -LiteralPath $cand -Destination $dstFile -Force
                        Write-Host "  [dep] bundled runtime DLL: $actualName"
                    }
                    if ($Scanned.Add($actualName)) { $ScanQueue.Enqueue($dstFile) }
                    break
                }
            }
        }
    }
} else {
    Write-Warning "Neither dumpbin.exe nor llvm-objdump.exe was found; falling back to minimal explicit DLL bundling."
    Get-ChildItem -LiteralPath $VcRuntimeDir -Filter "*.dll" -File |
        Where-Object { $_.Name -notlike "concrt*" -and $_.Name -notlike "vccorlib*" } |
        ForEach-Object {
            if ($CopiedDlls.Add($_.Name)) {
                Copy-Item -LiteralPath $_.FullName -Destination $StagePath -Force
            }
        }
    $FallbackDllPatterns = @(
        "amdhip64*.dll",
        "rocblas*.dll",
        "hipblaslt*.dll",
        "libhipblaslt*.dll",
        "*tensilelite*.dll",
        "*origami*.dll",
        "*rocm_kpack*.dll",
        "*rocprofiler-register*.dll",
        "*rocroller*.dll",
        "amd_comgr*.dll",
        "roctx*.dll",
        "libomp*.dll"
    )
    foreach ($dir in $HipDllDirs) {
        foreach ($pat in $FallbackDllPatterns) {
            Get-ChildItem -LiteralPath $dir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
                if ($CopiedDlls.Add($_.Name)) {
                    Copy-Item -LiteralPath $_.FullName -Destination $StagePath -Force
                }
            }
        }
    }
}

foreach ($pat in @("failnot_engine.dll", "amdhip64*.dll", "rocblas*.dll", "*hipblaslt*.dll", "amd_comgr*.dll")) {
    if (-not ($CopiedDlls | Where-Object { $_ -like $pat })) {
        throw "Missing required runtime DLL ($pat) in staged bundle ($StagePath / $HipRoot)."
    }
}

# 3. Bundle Tensile / hipBLASLt kernel library tables (filtered to TargetArches)
foreach ($libRel in @("bin\rocblas\library", "bin\hipblaslt\library", "lib\rocblas\library", "lib\hipblaslt\library")) {
    $srcLib = Join-Path $HipRoot $libRel
    if (-not (Test-Path -LiteralPath $srcLib -PathType Container)) { continue }
    $subName = ($libRel -split "\\")[-2]
    $dstLib = Join-Path $StagePath "$subName\library"
    if (Test-Path -LiteralPath $dstLib) { continue }

    if ($subName -eq "rocblas") {
        $allLibFiles = @(Get-ChildItem -LiteralPath $srcLib -File -ErrorAction SilentlyContinue)
        $archMatchedFiles = @()
        $commonFiles = @()
        $matchedArches = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
        foreach ($f in $allLibFiles) {
            $matchedThisFile = $false
            foreach ($arch in $TargetArches) {
                $archPattern = '(?<![A-Za-z0-9])' + [regex]::Escape($arch) + '(?![A-Za-z0-9])'
                if ($f.Name -match $archPattern) {
                    $matchedThisFile = $true
                    [void]$matchedArches.Add($arch)
                }
            }
            if ($matchedThisFile) {
                $archMatchedFiles += $f
            } elseif ($f.Name -notmatch 'gfx[0-9]') {
                $commonFiles += $f
            }
        }
        $matchedArchDirs = @()
        foreach ($arch in $TargetArches) {
            $cand = Join-Path $srcLib $arch
            if (Test-Path -LiteralPath $cand -PathType Container) {
                $matchedArchDirs += @{ Arch = $arch; Path = $cand }
                [void]$matchedArches.Add($arch)
            }
        }
        if ($archMatchedFiles.Count -gt 0 -or $matchedArchDirs.Count -gt 0) {
            $missingArches = @($TargetArches | Where-Object { -not $matchedArches.Contains($_) })
            $bundledNames = ($TargetArches | Where-Object { $matchedArches.Contains($_) }) -join ', '
            Write-Host "Bundling rocblas kernel library for $bundledNames ($($archMatchedFiles.Count) arch files, $($commonFiles.Count) common files from $srcLib)..."
            if ($missingArches.Count -gt 0) {
                Write-Warning "rocblas kernel tables missing in SDK for: $($missingArches -join ', ')."
            }
            New-Item -ItemType Directory -Force -Path $dstLib | Out-Null
            foreach ($f in $commonFiles) {
                Copy-Item -LiteralPath $f.FullName -Destination $dstLib -Force
            }
            foreach ($f in $archMatchedFiles) {
                Copy-Item -LiteralPath $f.FullName -Destination $dstLib -Force
            }
            foreach ($entry in $matchedArchDirs) {
                Copy-Item -Recurse -Force -LiteralPath $entry.Path -Destination (Join-Path $dstLib $entry.Arch)
            }
            continue
        }
        Write-Warning "No rocblas kernel library files matched target arch(es) ($($TargetArches -join ', ')) in $srcLib; falling back to full copy."
    }

    if ($subName -eq "hipblaslt") {
        $matchedArchDirs = @()
        $missingArchDirs = @()
        foreach ($arch in $TargetArches) {
            $cand = Join-Path $srcLib $arch
            if (Test-Path -LiteralPath $cand -PathType Container) {
                $matchedArchDirs += @{ Arch = $arch; Path = $cand }
            } else {
                $missingArchDirs += $arch
            }
        }
        if ($matchedArchDirs.Count -gt 0) {
            $bundledNames = ($matchedArchDirs | ForEach-Object { $_.Arch }) -join ', '
            Write-Host "Bundling hipblaslt kernel library for $bundledNames ($srcLib)..."
            if ($missingArchDirs.Count -gt 0) {
                Write-Warning "hipblaslt kernel tables missing in SDK for: $($missingArchDirs -join ', ') (native HIP kernels still embedded)."
            }
            New-Item -ItemType Directory -Force -Path $dstLib | Out-Null
            Get-ChildItem -LiteralPath $srcLib -File -ErrorAction SilentlyContinue | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $dstLib -Force
            }
            foreach ($entry in $matchedArchDirs) {
                Copy-Item -Recurse -Force -LiteralPath $entry.Path -Destination (Join-Path $dstLib $entry.Arch)
            }
            continue
        }
    }

    Write-Host "Bundling $subName kernel library ($srcLib)..."
    New-Item -ItemType Directory -Force -Path (Split-Path $dstLib) | Out-Null
    Copy-Item -Recurse -Force -LiteralPath $srcLib -Destination $dstLib
}

# 4. Bundle BLAS .kpack device code archives for targeted architectures (ROCm 10.2 kpack SDKs)
#    Only bundle BLAS kpacks actually used by rocBLAS/hipBLASLt (explicitly excluding hiptensor/etc.).
$KpackSrc = Join-Path $HipRoot ".kpack"
if (Test-Path -LiteralPath $KpackSrc -PathType Container) {
    $kpackFiles = @()
    foreach ($arch in $TargetArches) {
        $archPattern = '(?<![A-Za-z0-9])' + [regex]::Escape($arch) + '(?![A-Za-z0-9])'
        $archMatches = @(
            Get-ChildItem -LiteralPath $KpackSrc -Filter "*blas*$arch*.kpack" -File -Force -ErrorAction SilentlyContinue |
            Where-Object { $null -ne $_ -and $_.Name -match $archPattern -and $_.Name -notlike "*hiptensor*" }
        )
        if ($archMatches.Count -eq 0) {
            Write-Warning "No BLAS .kpack device archive found in $KpackSrc for target $arch."
        } else {
            $kpackFiles += $archMatches
        }
    }
    $kpackFiles = @($kpackFiles | Sort-Object -Property Name -Unique)
    if ($kpackFiles.Count -gt 0) {
        $KpackDst = Join-Path $StagePath ".kpack"
        New-Item -ItemType Directory -Force -Path $KpackDst | Out-Null
        Write-Host "Bundling $($kpackFiles.Count) BLAS .kpack archive(s): $(($kpackFiles | ForEach-Object Name) -join ', ')..."
        foreach ($kf in $kpackFiles) {
            Copy-Item -LiteralPath $kf.FullName -Destination $KpackDst -Force
        }
    }
}

# 5. Generate self-contained Windows batch launchers (parity with package_linux_portable.sh;
#    supports Gemma 4 26B/31B and Qwen4-35B-A3B, without nested if-blocks around %* so literal
#    parentheses and exclamation marks in paths/prompts stay intact).
$ResolveEnvSnippet = @'
set "ROOT=%~dp0"
if not defined G4_MODEL_DIR set "G4_MODEL_DIR=%ROOT%model"
if not defined G4_MMPROJ_DIR set "G4_MMPROJ_DIR=%ROOT%mmproj"
if exist "%ROOT%rocblas\library\" set "ROCBLAS_TENSILE_LIBPATH=%ROOT%rocblas\library"
set "_G4_LT_DIR="
set "_G4_LT_COUNT=0"
for /d %%D in ("%ROOT%hipblaslt\library\gfx*") do (
    set /a "_G4_LT_COUNT+=1"
    set "_G4_LT_DIR=%%~fD"
)
if "%_G4_LT_COUNT%"=="1" set "HIPBLASLT_TENSILE_LIBPATH=%_G4_LT_DIR%"
if "%_G4_LT_COUNT%"=="0" if exist "%ROOT%hipblaslt\library\TensileLibrary*" set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"
if not "%_G4_LT_COUNT%"=="0" if not "%_G4_LT_COUNT%"=="1" set "HIPBLASLT_TENSILE_LIBPATH=%ROOT%hipblaslt\library"
'@

$RunBat = @"
@echo off
setlocal
$ResolveEnvSnippet
if "%~1"=="--help" goto :usage
if "%~1"=="-h" goto :usage
goto :dispatch

:usage
echo Usage: run_gemma4.bat [model_path_or_name] [extra g4_infer args...]
echo Supports Gemma 4 26B-A4B / 31B and Qwen4-35B-A3B GGUF checkpoints.
echo.
echo GPU selection (Windows HIP auto-selection skips unsupported APU iGPUs):
echo   --gpu ^<auto^|N^>               Select AMD GPU by HIP index N or auto
echo   --devices ^<0,1,...^>          Explicit GPU index list
echo   --list-gpus                  List detected AMD HIP GPUs and exit
echo.
echo Model ^& projector discovery:
echo   Place .gguf checkpoints in .\model. Keep all parts of a split GGUF together.
echo   Place optional Gemma 4 / Qwen4 vision projectors in .\mmproj.
echo   Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in .\model.
echo   --list-models                List discovered models in model\ and projectors in mmproj\
echo   --model-dir ^<DIR^>            Override model directory (env: G4_MODEL_DIR)
echo   --mmproj-dir ^<DIR^>           Override mmproj directory (env: G4_MMPROJ_DIR)
echo.
echo Speed, LoRA ^& MTP speculative modes:
echo   --fast ^| --no-fast           Unified fast mode (env: G4_FAST=1)
echo   --mtp-model ^<path^|name^|auto^> Opt-in Gemma 4 26B/31B MTP assistant GGUF (+0 B VRAM when omitted)
echo   --lora ^<path^> [--lora-scale F]  Optional Qwen4-35B GGUF LoRA adapter
echo   --ple-cache-mib ^<N^>          Qwen4 Layer-1 PLE host RAM cache in MiB (0 = NVMe streaming)
echo   set G4_ULTRA_FAST=1          Ultra-fast skip3 1-pass prefill mode
echo   set G4_FP16_PREFILL_FAST_WMMA=0  0-bit exact FP32 prefill mode
echo.
echo Sampling, tools, KV cache ^& offload:
echo   --greedy                     Deterministic exact argmax decoding
echo   --tools-json ^<path^>          OpenAI tool schema JSON for chat tool-call parsing
echo   --kv-k-format ^<f16^|q8_0^|q4_0^> --kv-v-format ^<f16^|q8_0^|q4_0^>
echo   --kv-transform ^<none^|hadamard^|bms^|hadamard_bms^>
echo   --paged-kv --kv-pool-tokens ^<N^|auto^>
echo   --auto-offload ^| --no-auto-offload  --elastic-offload ^| --no-elastic-offload
echo   --offload-experts-per-layer ^<N^> --vram-budget-mib ^<N^> --vram-reserve-mib ^<N^>
echo.
echo Opt-in multimodal still-image vision (+0 B VRAM when omitted):
echo   --mmproj ^<path^|name^|auto^> --image ^<path^>
echo   --vision ^<resident^|dynamic^>  dynamic pins weights in host RAM (borrows VRAM on demand)
echo   --vision-max-tokens ^<N^>      Gemma 4: 70^|140^|280^|560^|1120 (def 280); Qwen4: 16..4096 (def 576)
echo   --vision-batch-tokens ^<auto^|N^>
exit /b 0

:dispatch
if "%~1"=="" goto :auto
set "_FIRST=%~1"
if "%_FIRST:~0,1%"=="-" goto :flags_only
"%ROOT%g4_infer.exe" --diagnostic run ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph --model %*
exit /b %ERRORLEVEL%

:flags_only
"%ROOT%g4_infer.exe" --diagnostic run ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph %*
exit /b %ERRORLEVEL%

:auto
"%ROOT%g4_infer.exe" --model auto --diagnostic run ^
    --kv-format f16 --backend packed4 --prefill-backend wmma ^
    --prefill-chunk 1024 --fast-attention --tiled-prefill-attention ^
    --decode-graph
exit /b %ERRORLEVEL%
"@

$ServeBat = @"
@echo off
setlocal
$ResolveEnvSnippet
if "%~1"=="--help" goto :usage
if "%~1"=="-h" goto :usage
goto :dispatch

:usage
echo Usage: serve_gemma4.bat [model_path_or_name] [extra failnot-server args...]
echo Supports Gemma 4 26B-A4B / 31B and Qwen4-35B-A3B GGUF checkpoints.
echo.
echo GPU selection (Windows HIP auto-selection skips unsupported APU iGPUs):
echo   --gpu ^<auto^|N^>               Select AMD GPU by HIP index N or auto
echo   --devices ^<0,1,...^>          Explicit GPU index list
echo   --list-gpus                  List detected AMD HIP GPUs and exit
echo.
echo Model ^& projector discovery:
echo   Place .gguf checkpoints in .\model. Keep all parts of a split GGUF together.
echo   Place optional Gemma 4 / Qwen4 vision projectors in .\mmproj.
echo   Omit [model_path_or_name] (or pass auto) to auto-select a unique .gguf in .\model.
echo   --list-models                List discovered models in model\ and projectors in mmproj\
echo.
echo Default: OpenAI-compatible HTTP/SSE server on http://127.0.0.1:8080
echo   --host 127.0.0.1 --port 8080
echo   --fast ^| --no-fast           Unified fast mode (env: G4_FAST=1)
echo   --mtp-model ^<path^|name^|auto^> Opt-in Gemma 4 26B/31B MTP assistant GGUF
echo   --lora ^<path^> [--lora-scale F]  Optional Qwen4-35B GGUF LoRA adapter
echo   --ple-cache-mib ^<N^>          Qwen4 Layer-1 PLE host RAM cache in MiB (0 = NVMe streaming)
echo   --sessions 4 --context 200000 --paged-kv --kv-pool-tokens ^<N^|auto^>
echo   --kv-k-format ^<f16^|q8_0^|q4_0^> --kv-v-format ^<f16^|q8_0^|q4_0^>
echo   --kv-transform ^<none^|hadamard^|bms^|hadamard_bms^>
echo   --auto-offload ^| --no-auto-offload  --elastic-offload ^| --no-elastic-offload
echo   --offload-experts-per-layer ^<N^> --vram-budget-mib ^<N^> --vram-reserve-mib ^<N^>
echo   --prefix-cache ^| --no-prefix-cache ^| --shared-prefix-cache
echo   --mmproj ^<path^|name^|auto^> [--vision ^<resident^|dynamic^>] [--vision-max-tokens ^<N^>]
echo   --thinking ^| --no-thinking ^| --thinking-budget ^<N^>
echo   --temp 1.0 --top-k 64 --top-p 0.95 --repeat-penalty 1.0
exit /b 0

:dispatch
if "%~1"=="" goto :auto
set "_FIRST=%~1"
if "%_FIRST:~0,1%"=="-" goto :flags_only
"%ROOT%failnot-server.exe" --model %*
exit /b %ERRORLEVEL%

:flags_only
"%ROOT%failnot-server.exe" %*
exit /b %ERRORLEVEL%

:auto
"%ROOT%failnot-server.exe"
exit /b %ERRORLEVEL%
"@

$BenchBat = @"
@echo off
setlocal
$ResolveEnvSnippet
if "%~1"=="" goto :usage
if "%~1"=="--help" goto :usage
if "%~1"=="-h" goto :usage
goto :run

:usage
echo Usage: bench_gemma4.bat ^<path\to\model.gguf^> [extra g4_engine_bench args...]
echo.
echo Prefill modes (default: skip0):
echo   set G4_ULTRA_FAST=1              (ultra-fast skip3 mode)
echo   set G4_FP16_PREFILL_FAST_WMMA=0  (0-bit exact FP32 mode)
echo.
echo Options:
echo   --greedy                         (deterministic exact argmax decoding)
echo   --kv-k-format ^<f16^|q8_0^|q4_0^> --kv-v-format ^<f16^|q8_0^|q4_0^>
echo   --kv-transform ^<none^|hadamard^|bms^|hadamard_bms^>
echo   --paged-kv --kv-pool-tokens ^<N^|auto^>
exit /b 1

:run
"%ROOT%g4_engine_bench.exe" ^
    --concurrency 1 --context 16384 --kv-format f16 --backend packed4 ^
    --prefill-backend wmma --native-prefill-chunk 1024 --prefill-chunk 1024 ^
    --fast-attention --tiled-prefill-attention --decode-graph ^
    --execution batched_decode --local-attention-splits 32 --global-attention-splits 32 ^
    --prompt-tokens 5000 --generated-tokens 64 --warmup 1 --repetitions 1 ^
    --diagnostic win64_portable --model %*
"@

Set-Content -LiteralPath (Join-Path $StagePath "run_gemma4.bat") -Value $RunBat -Encoding ASCII
Set-Content -LiteralPath (Join-Path $StagePath "serve_gemma4.bat") -Value $ServeBat -Encoding ASCII
Set-Content -LiteralPath (Join-Path $StagePath "bench_gemma4.bat") -Value $BenchBat -Encoding ASCII

# 6. Copy project licenses, docs, and third-party/ROCm notices
foreach ($doc in @("LICENSE", "README.md", "README.ko.md", "README.ja.md", "README.zh-CN.md")) {
    $srcDoc = Join-Path $RepoRoot $doc
    if (Test-Path -LiteralPath $srcDoc -PathType Leaf) {
        Copy-Item -LiteralPath $srcDoc -Destination $StagePath -Force
    }
}
$DocsDir = Join-Path $RepoRoot "docs"
if (Test-Path -LiteralPath $DocsDir -PathType Container) {
    $StageDocs = Join-Path $StagePath "docs"
    New-Item -ItemType Directory -Force -Path $StageDocs | Out-Null
    Get-ChildItem -LiteralPath $DocsDir -Filter "*.md" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $StageDocs -Force
    }
}
foreach ($pair in @(
    @("src\blas_local_pv\LICENSE", "LICENSE.blas_local_pv.txt"),
    @("third_party\stb\LICENSE", "LICENSE.stb.txt"),
    @("src\blas_local_pv\LICENSE", "src\blas_local_pv\LICENSE"),
    @("third_party\stb\LICENSE", "third_party\stb\LICENSE"),
    @("third_party\ggml\LICENSE", "third_party\ggml\LICENSE")
)) {
    $src = Join-Path $RepoRoot $pair[0]
    if (Test-Path -LiteralPath $src -PathType Leaf) {
        $dst = Join-Path $StagePath $pair[1]
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
}
foreach ($noticeRel in @("share\doc", "share\licenses")) {
    $noticeRoot = Join-Path $HipRoot $noticeRel
    if (-not (Test-Path -LiteralPath $noticeRoot -PathType Container)) { continue }
    Get-ChildItem -LiteralPath $noticeRoot -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '^(license|notice|copying|copyright)'
    } | ForEach-Object {
        $rel = $_.FullName.Substring($HipRoot.Length).TrimStart('\')
        $dst = Join-Path $StagePath "licenses\rocm\$rel"
        New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
        Copy-Item -LiteralPath $_.FullName -Destination $dst -Force
    }
}

Write-Host "Portable bundle staged at: $StagePath"
Write-Host "Checking executable startup with the bundled runtime..."
$SavedEnvironment = @{}
$RuntimeVariables = @("PATH", "HIP_PATH", "ROCM_PATH", "ROCM_HOME", "HIP_DEVICE_LIB_PATH",
                      "ROCBLAS_TENSILE_LIBPATH", "HIPBLASLT_TENSILE_LIBPATH")
Push-Location -LiteralPath $StagePath
try {
    foreach ($name in $RuntimeVariables) {
        $SavedEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
        [Environment]::SetEnvironmentVariable($name, $null, "Process")
    }
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    foreach ($exe in $PortableExecutables) {
        & (Join-Path $StagePath $exe) --help | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "$exe did not start with the bundled DLLs (exit $LASTEXITCODE)." }
    }
    foreach ($bat in @("run_gemma4.bat", "serve_gemma4.bat")) {
        & cmd.exe /d /c ".\$bat --help" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "$bat --help failed (exit $LASTEXITCODE)." }
    }
} finally {
    foreach ($name in $SavedEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $SavedEnvironment[$name], "Process")
    }
    Pop-Location
}

if (-not $SkipZip) {
    if (-not (Test-Path -LiteralPath $DistRootFull)) {
        New-Item -ItemType Directory -Force -Path $DistRootFull | Out-Null
    }
    if (Test-Path -LiteralPath $ZipFullPath) { Remove-Item -Force -LiteralPath $ZipFullPath }
    if (Test-Path -LiteralPath $ShaFullPath) { Remove-Item -Force -LiteralPath $ShaFullPath }
    Write-Host "Compressing portable archive to: $ZipFullPath ..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $StagePath, $ZipFullPath, [System.IO.Compression.CompressionLevel]::Optimal, $false)
    $hash = (Get-FileHash -LiteralPath $ZipFullPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -LiteralPath $ShaFullPath -Value ("$hash  $(Split-Path $ZipFullPath -Leaf)") -Encoding ASCII
    $sizeMiB = [math]::Round((Get-Item -LiteralPath $ZipFullPath).Length / 1MB, 2)
    Write-Host "Done: $ZipFullPath ($sizeMiB MiB)"
    Write-Host "SHA256: $hash"
}
