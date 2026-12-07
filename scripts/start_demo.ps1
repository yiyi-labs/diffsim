param([switch]$NoBrowser, [int]$Port = 18765)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Project environment missing. Run scripts/setup.ps1 first.' }
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'frontend\dist\index.html'))) { throw 'Frontend build missing. Run npm run build in frontend.' }
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONIOENCODING = 'utf-8'
$url = "http://127.0.0.1:$Port"
if (-not $NoBrowser) {
    try { $existing = Invoke-RestMethod "$url/api/health" -TimeoutSec 2 } catch { $existing=$null }
    if ($existing -and $existing.service -eq 'thermotwin') { Start-Process $url; Write-Host "ThermoTwin already running: $url"; exit 0 }
    if ($existing) { throw "Port $Port is occupied by a different service." }
    New-Item -ItemType Directory -Force (Join-Path $projectRoot 'artifacts\logs') | Out-Null
    $serverProcess=Start-Process -FilePath $pythonPath -ArgumentList @('-m','uvicorn','thermotwin.server:app','--host','127.0.0.1','--port',"$Port") -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $projectRoot 'artifacts\logs\server.log') -RedirectStandardError (Join-Path $projectRoot 'artifacts\logs\server-error.log') -PassThru
    @{pid=$serverProcess.Id;start_time=$serverProcess.StartTime.ToUniversalTime().ToString('o');port=$Port} | ConvertTo-Json | Set-Content (Join-Path $projectRoot 'artifacts\server-process.json')
    for ($attempt=0; $attempt -lt 40; $attempt++) {
        try { $health = Invoke-RestMethod "$url/api/health" -TimeoutSec 2; if ($health.service -eq 'thermotwin') { Start-Process $url; Write-Host "ThermoTwin ready: $url"; exit 0 } } catch { Start-Sleep -Milliseconds 250 }
    }
    throw 'Service did not become ready. Check artifacts/logs/server-error.log.'
}
& $pythonPath -m uvicorn thermotwin.server:app --host 127.0.0.1 --port $Port
