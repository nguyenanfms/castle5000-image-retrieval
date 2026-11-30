param([int]$TimeoutSeconds = 120)

$ErrorActionPreference = 'Stop'
$ReviewModel = $env:CASTLE_OLLAMA_FRAME_MODEL
if ([string]::IsNullOrWhiteSpace($ReviewModel)) { $ReviewModel = 'qwen3-vl:4b-instruct' }

for ($attempt = 1; $attempt -le 10; $attempt++) {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null
        break
    } catch {
        if ($attempt -eq 10) { throw }
        Start-Sleep -Milliseconds 500
    }
}

$body = @{
    model = $ReviewModel.Trim()
    messages = @()
    stream = $false
    keep_alive = '15m'
    options = @{ num_ctx = 4096 }
} | ConvertTo-Json -Compress -Depth 4

$elapsed = Measure-Command {
    $result = Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/chat' -Method Post `
        -ContentType 'application/json' -Body $body -TimeoutSec $TimeoutSeconds
}
if (!$result.done) { throw 'Ollama did not complete the model load.' }
Write-Host ('Ollama model ready in {0:N1} seconds: {1}' -f $elapsed.TotalSeconds, $ReviewModel)
