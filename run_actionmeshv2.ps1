# Helper script to install ActionMeshV2 with CUDA in an isolated venv
# and run Video -> 4D or {Video + 3D} -> 4D inference on your RTX 4090.
# Outputs nodes.npz which loads directly into /project1/ActionMeshV2 in TD/v1.toe!

param(
    [Parameter(Mandatory=$false)]
    [ValidateSet("setup", "camel", "kangaroo", "custom")]
    [string]$Mode = "setup",
    [string]$InputPath = "",
    [string]$AssetPath = "",
    [string]$OutputPath = "output\custom",
    [ValidateSet("mesh", "gaussians")]
    [string]$Representation = "gaussians"
)

$ErrorActionPreference = "Stop"
$RepoDir = $PSScriptRoot
$VenvDir = Join-Path $PSScriptRoot ".venv-cuda"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

if ($Mode -eq "setup") {
    Write-Host "=== ActionMeshV2 CUDA Setup (RTX 4090) ===" -ForegroundColor Cyan
    if (-not (Test-Path $VenvDir)) {
        python -m venv $VenvDir
    }
    Push-Location $RepoDir
    git submodule update --init --recursive
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
    & $VenvPy -m pip install -r requirements.txt
    & $VenvPy -m pip install -e .

    # Auto-detect VS 2022+ BuildTools (C++20 required for torch 2.14 headers) and build gsplat CUDA
    $vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcvars)) {
        $vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    }
    $cudaHome = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
    if ((Test-Path $vcvars) -and (Test-Path $cudaHome)) {
        Write-Host "Building diso CUDA extension with VS 2022 + CUDA 13.0..." -ForegroundColor Cyan
        cmd /c "`"$vcvars`" && set `"CUDA_HOME=$cudaHome`" && set `"DISTUTILS_USE_SDK=1`" && `"$VenvPy`" -m pip install diso --no-build-isolation"

        Write-Host "Building gsplat 1.5.3 CUDA extension with VS 2022 + CUDA 13.0 (C++20 patch)..." -ForegroundColor Cyan
        $tmp = Join-Path $env:TEMP "gsplat_src_amv2"
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        & $VenvPy -m pip download --no-deps --no-build-isolation --no-binary gsplat -d $tmp gsplat==1.5.3
        $tgz = Get-ChildItem "$tmp\gsplat-*.tar.gz" | Select-Object -First 1
        tar -xzf $tgz.FullName -C $tmp
        $src = Get-ChildItem "$tmp\gsplat-*" -Directory | Select-Object -First 1
        $setupPy = Join-Path $src.FullName "setup.py"
        (Get-Content $setupPy -Raw) -replace 'c\+\+17', 'c++20' | Set-Content -Path $setupPy
        cmd /c "`"$vcvars`" && set `"CUDA_HOME=$cudaHome`" && set `"DISTUTILS_USE_SDK=1`" && `"$VenvPy`" -m pip install --force-reinstall --no-deps --no-build-isolation `"$($src.FullName)`""
    } else {
        Write-Host "Note: VS 2022 Build Tools or CUDA 13.0 not found; skipping gsplat CUDA build (mesh mode works out of the box)." -ForegroundColor Yellow
    }
    Pop-Location
    Write-Host "Setup complete! Now run: .\run_actionmeshv2.ps1 -Mode kangaroo" -ForegroundColor Green
    exit 0
}

if (-not (Test-Path $VenvPy)) {
    throw "CUDA venv not found. Run .\run_actionmeshv2.ps1 -Mode setup first."
}

Push-Location $RepoDir
switch ($Mode) {
    "camel" {
        & $VenvPy inference\video_to_4d.py --input assets\camel --asset assets\camel.ply --representation gaussians --output ..\output\camel
        Write-Host "Done! Point ActionMeshV2.par.Nodesfile to: $PSScriptRoot\output\camel\nodes.npz" -ForegroundColor Green
    }
    "kangaroo" {
        & $VenvPy inference\video_to_4d.py --input assets\kangaroo --asset assets\kangaroo.glb --representation mesh --output ..\output\kangaroo
        Write-Host "Done! Point ActionMeshV2.par.Nodesfile to: $PSScriptRoot\output\kangaroo\nodes.npz" -ForegroundColor Green
    }
    "custom" {
        if (-not $InputPath) { throw "-InputPath is required for -Mode custom" }
        $argsList = @("inference\video_to_4d.py", "--input", $InputPath, "--representation", $Representation, "--output", $OutputPath)
        if ($AssetPath) { $argsList += @("--asset", $AssetPath) }
        & $VenvPy @argsList
        Write-Host "Done! Point ActionMeshV2.par.Nodesfile to: $OutputPath\nodes.npz" -ForegroundColor Green
    }
}
Pop-Location
