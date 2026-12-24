param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
$workspaceDir = Split-Path -Parent $projectDir
$pythonPath = Join-Path $projectDir '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = Join-Path $workspaceDir '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Tao moi truong Python trong .venv cua project theo docs/setup.md.'
}
if (-not (Test-Path -LiteralPath (Join-Path $projectDir '.env'))) {
    throw 'Can tao file .env va cau hinh Gemini truoc khi chay.'
}

# Process-local overrides only. Keep Gemini credentials in the existing .env.
$overrides = @{
    QA_LOCAL_MODE = 'false'
    QA_ENABLED = 'true'
    QA_RETRIEVAL_ENABLED = 'true'
    SESSION_COOKIE_SECURE = 'false'
    HF_HOME = (Join-Path $projectDir '.cache\huggingface')
    PYTHONUTF8 = '1'
}
$previousValues = @{}
foreach ($name in $overrides.Keys) {
    $previousValues[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    [Environment]::SetEnvironmentVariable($name, $overrides[$name], 'Process')
}
Push-Location $projectDir
try {
    Write-Host "Castle5000 DRES: http://127.0.0.1:$Port"
    Write-Host 'Dang nhap DRES va nhap Run ID de nop bai. Bam Ctrl+C de dung.'
    & $pythonPath -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port
}
finally {
    Pop-Location
    foreach ($name in $overrides.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previousValues[$name], 'Process')
    }
}
