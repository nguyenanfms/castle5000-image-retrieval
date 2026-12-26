param([string]$Python = "python")
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$Repository = Split-Path (Get-Location).Path -Parent
$Interpreter = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'

git -C $Repository -c lfs.activitytimeout=30 -c lfs.transfer.maxretries=2 lfs pull '--include=runtime/castle5000-media.zip,runtime/castle5000-siglip2.zip' '--exclude='
if ($LASTEXITCODE -ne 0) { Write-Warning 'Git LFS did not finish. The preparation step will retry via the GitHub download endpoint.' }

if (-not (Test-Path -LiteralPath $Interpreter)) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create .venv. Install 64-bit Python 3.11 or 3.12, then retry.' }
}
$env:PIP_CACHE_DIR = Join-Path (Get-Location).Path '.cache\pip'
& $Interpreter -m pip show torch | Out-Null
$HasTorch = $LASTEXITCODE -eq 0
& $Interpreter -m pip show torchvision | Out-Null
if (-not $HasTorch -or $LASTEXITCODE -ne 0) {
    & $Interpreter -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Cannot install the CPU PyTorch packages in .venv.' }
}

& $Interpreter -m scripts.prepare_release --fetch-archives
if ($LASTEXITCODE -ne 0) { throw 'Release preparation failed. Rerun this script to resume the downloads.' }
& "$PSScriptRoot\setup.ps1" -Python $Interpreter

if (-not (Test-Path -LiteralPath 'artifacts\CURRENT.json')) {
    & "$PSScriptRoot\build_index.ps1" -Python $Interpreter
}
Write-Host 'Ready. Run .\scripts\start.ps1 and open http://127.0.0.1:8008/'
