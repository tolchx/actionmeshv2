# Cross-machine CUDA installer & inference runner for ActionMeshV2 + TouchDesigner POPs.
# Auto-detects installed CUDA Toolkit (12.4/12.6/12.8/13.0), NVIDIA GPU compute capability,
# and Visual Studio 2022+ Build Tools (via vswhere.exe) to build diso + gsplat natively.
# Outputs nodes.npz + assets directly into output/<mode>/ for /project1/ActionMeshV2 in TD/v1.toe!

param(
    [Parameter(Mandatory=$false)]
    [ValidateSet("setup", "camel", "kangaroo", "alien", "robot_dance", "custom")]
    [string]$Mode = "setup",
    [string]$InputPath = "",
    [string]$AssetPath = "",
    [string]$OutputPath = "output\custom",
    [ValidateSet("mesh", "gaussians")]
    [string]$Representation = "mesh",
    [switch]$LowVram
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
$VenvDir = Join-Path $PSScriptRoot ".venv-cuda"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

function Find-CudaToolkit {
    if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
        return $env:CUDA_PATH
    }
    $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $dirs = Get-ChildItem $cudaRoot -Directory | Sort-Object {
            if ($_.Name -match '^v(\d+)\.(\d+)') { [version]"$($Matches[1]).$($Matches[2])" } else { [version]"0.0" }
        } -Descending
        foreach ($d in $dirs) {
            if (Test-Path (Join-Path $d.FullName "bin\nvcc.exe")) {
                return $d.FullName
            }
        }
    }
    return $null
}

function Get-TorchCudaTag([string]$cudaHome) {
    if ($cudaHome -and ($cudaHome -match 'v(\d+)\.(\d+)')) {
        $maj = [int]$Matches[1]; $min = [int]$Matches[2]
        if ($maj -ge 13) { return "cu130" }
        if ($maj -eq 12 -and $min -ge 8) { return "cu128" }
        if ($maj -eq 12 -and $min -ge 6) { return "cu126" }
        return "cu124"
    }
    return "cu126"
}

function Find-VS2022VcVars {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -version "[17.0,)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($vsPath) {
            $vc = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vc) { return $vc }
        }
    }
    $fallbacks = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($f in $fallbacks) {
        if (Test-Path $f) { return $f }
    }
    return $null
}

if ($Mode -eq "setup") {
    Write-Host "=== ActionMeshV2 CUDA Setup (Cross-Machine Auto-Detect) ===" -ForegroundColor Cyan
    $cudaHome = Find-CudaToolkit
    $cuTag = Get-TorchCudaTag $cudaHome
    $vcvars = Find-VS2022VcVars
    Write-Host "Detected CUDA Toolkit: $(if ($cudaHome) { $cudaHome } else { 'None (using default cu126)' }) -> PyTorch index: $cuTag" -ForegroundColor Gray
    Write-Host "Detected VS 2022+ C++: $(if ($vcvars) { $vcvars } else { 'Not found (install VS 2022 Build Tools for diso/gsplat)' })" -ForegroundColor Gray

    if (-not (Test-Path $VenvDir)) {
        python -m venv $VenvDir
    }
    Push-Location $RepoDir
    git submodule update --init --recursive
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$cuTag"
    & $VenvPy -m pip install -r requirements.txt
    & $VenvPy -m pip install -e .

    # Auto-detect GPU compute capability for faster, architecture-exact CUDA builds
    $arch = & $VenvPy -c "import torch; print(f'{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}' if torch.cuda.is_available() else '')" 2>$null
    if ($arch) { Write-Host "Detected NVIDIA GPU compute capability: sm_$($arch.Replace('.',''))" -ForegroundColor Gray }

    if ($vcvars -and $cudaHome) {
        $archEnv = if ($arch) { "set `"TORCH_CUDA_ARCH_LIST=$arch`" && " } else { "" }

        Write-Host "Building diso CUDA extension (required for Video -> 4D Mesh)..." -ForegroundColor Cyan
        cmd /c "`"$vcvars`" && set `"CUDA_HOME=$cudaHome`" && set `"DISTUTILS_USE_SDK=1`" && $archEnv`"$VenvPy`" -m pip install diso --no-build-isolation"

        Write-Host "Building gsplat 1.5.3 CUDA extension with C++20 patch (required for 3D Gaussians)..." -ForegroundColor Cyan
        $tmp = Join-Path $env:TEMP "gsplat_src_amv2"
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        & $VenvPy -m pip download --no-deps --no-build-isolation --no-binary gsplat -d $tmp gsplat==1.5.3
        $tgz = Get-ChildItem "$tmp\gsplat-*.tar.gz" | Select-Object -First 1
        tar -xzf $tgz.FullName -C $tmp
        $src = Get-ChildItem "$tmp\gsplat-*" -Directory | Select-Object -First 1
        $setupPy = Join-Path $src.FullName "setup.py"
        (Get-Content $setupPy -Raw) -replace 'c\+\+17', 'c++20' | Set-Content -Path $setupPy
        cmd /c "`"$vcvars`" && set `"CUDA_HOME=$cudaHome`" && set `"DISTUTILS_USE_SDK=1`" && $archEnv`"$VenvPy`" -m pip install --force-reinstall --no-deps --no-build-isolation `"$($src.FullName)`""
    } else {
        Write-Host "Note: VS 2022+ Build Tools or CUDA Toolkit not found; skipping diso/gsplat CUDA builds ({Video + 3D} -> 4D Mesh works out of the box)." -ForegroundColor Yellow
        Write-Host "To install VS 2022 Build Tools: winget install Microsoft.VisualStudio.2022.BuildTools --override `"--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`"" -ForegroundColor Yellow
    }

    Write-Host "`n=== Verification ===" -ForegroundColor Cyan
    & $VenvPy -c "import torch, importlib.util; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None', 'diso:', importlib.util.find_spec('diso') is not None, 'gsplat.csrc:', importlib.util.find_spec('gsplat.csrc') is not None)"
    Pop-Location
    Write-Host "Setup complete! Open TD\v1.toe or run: .\run_actionmeshv2.ps1 -Mode kangaroo" -ForegroundColor Green
    exit 0
}

if (-not (Test-Path $VenvPy)) {
    throw "CUDA venv not found. Run .\run_actionmeshv2.ps1 -Mode setup first."
}

$extra = @()
if ($LowVram) { $extra += "--low_vram" }

Push-Location $RepoDir
switch ($Mode) {
    "camel" {
        & $VenvPy inference\video_to_4d.py --input assets\camel --asset assets\camel.ply --representation gaussians --output output\camel_ref @extra
        Write-Host "Done! Open TD\v1.toe and select Videosource = Camel Ref." -ForegroundColor Green
    }
    "kangaroo" {
        & $VenvPy inference\video_to_4d.py --input assets\kangaroo --asset assets\kangaroo.glb --representation mesh --output output\kangaroo_ref @extra
        Write-Host "Done! Open TD\v1.toe and select Videosource = Kangaroo Ref." -ForegroundColor Green
    }
    "alien" {
        & $VenvPy inference\video_to_4d.py --input assets\alien --representation mesh --output output\alien_ref @extra
        Write-Host "Done! Open TD\v1.toe and select Videosource = Alien Ref." -ForegroundColor Green
    }
    "robot_dance" {
        & $VenvPy inference\video_to_4d.py --input assets\robot_dance --representation gaussians --output output\robot_dance_ref --low_vram @extra
        Write-Host "Done! Open TD\v1.toe and select Videosource = Robot Dance Ref." -ForegroundColor Green
    }
    "custom" {
        if (-not $InputPath) { throw "-InputPath is required for -Mode custom" }
        $argsList = @("inference\video_to_4d.py", "--input", $InputPath, "--representation", $Representation, "--output", $OutputPath)
        if ($AssetPath) { $argsList += @("--asset", $AssetPath) }
        $argsList += $extra
        & $VenvPy @argsList
        Write-Host "Done! Point ActionMeshV2.par.Nodesfile to: $OutputPath\nodes.npz" -ForegroundColor Green
    }
}
Pop-Location
