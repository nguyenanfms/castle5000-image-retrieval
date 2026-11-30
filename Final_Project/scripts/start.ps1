param([string]$Python = "", [int]$Port = 8006, [switch]$EnablePaidReview, [switch]$EnableHintPipeline)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\python.ps1"
$Interpreter = Get-CastlePython $Python
$siglipSettings = Get-Content -LiteralPath '.\config.json' -Raw -Encoding UTF8 | ConvertFrom-Json
if ($siglipSettings.siglip2_dir -and (Test-Path -LiteralPath $siglipSettings.siglip2_dir -PathType Container)) {
    $siglipPath = (Resolve-Path -LiteralPath $siglipSettings.siglip2_dir).Path
    $env:PYTHONPATH = (@($siglipPath, $env:PYTHONPATH) | Where-Object { $_ }) -join [IO.Path]::PathSeparator
    if (!$env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = '4' }
    if (!$env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS = '4' }
    if (!$env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS = '1' }
}
$env:CASTLE_ENABLE_PAID_REVIEW = if ($EnablePaidReview) { '1' } else { '0' }
$env:CASTLE_ENABLE_HINT_PIPELINE = if ($EnableHintPipeline) { '1' } else { '0' }
try {
    Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null
} catch {
    $Ollama = Get-Command ollama.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($Ollama) {
        $env:OLLAMA_HOST = '127.0.0.1:11434'
        $env:OLLAMA_NO_CLOUD = '1'
        $env:OLLAMA_FLASH_ATTENTION = '1'
        $env:OLLAMA_KV_CACHE_TYPE = 'q8_0'
        $env:LLAMA_ARG_CACHE_RAM = '256'
        New-Item -ItemType Directory -Path '.runtime' -Force | Out-Null
        Start-Process -FilePath $Ollama.Source -ArgumentList 'serve' -WindowStyle Hidden `
            -RedirectStandardOutput '.runtime\ollama.stdout.log' -RedirectStandardError '.runtime\ollama.stderr.log'
    }
}
if (!$EnableHintPipeline) {
    New-Item -ItemType Directory -Path '.runtime' -Force | Out-Null
    $WarmScript = Join-Path $PSScriptRoot 'warm_review.ps1'
    try {
        Start-Process powershell.exe -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',('"{0}"' -f $WarmScript) `
            -WindowStyle Hidden -RedirectStandardOutput ".runtime\review-warmup-$Port.stdout.log" `
            -RedirectStandardError ".runtime\review-warmup-$Port.stderr.log"
    } catch {
        Write-Warning 'Could not start Ollama warmup. Local search is available.'
    }
}
Write-Host "Mo trinh duyet: http://127.0.0.1:$Port"
Write-Host "Ctrl+C de dung server."
& $Interpreter -m castle serve --port $Port
