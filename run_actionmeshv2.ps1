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
    & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
    & $VenvPy -m pip install -r requirements.txt
    & $VenvPy -m pip install -e .
    if (Get-Command cl -ErrorAction SilentlyContinue) {
        & $VenvPy -m pip install diso --no-build-isolation
        & $VenvPy -m pip install gsplat --no-binary gsplat --no-build-isolation
    } else {
        Write-Host "Note: MSVC (cl.exe) not found in PATH; skipping diso/gsplat (mesh mode works out of the box)." -ForegroundColor Yellow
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
