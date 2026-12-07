# One-click launcher for the ThermoTwin report (called by start.bat).
param([int]$Port = 18765, [switch]$NoBrowser)
# native tools write progress to stderr; failures are detected via $LASTEXITCODE
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
try { $Host.UI.RawUI.WindowTitle = 'ThermoTwin · 电机温度微分方程模型' } catch {}
if ($env:THERMO_NO_BROWSER) { $NoBrowser = $true }
$url = "http://127.0.0.1:$Port/"
$py = Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $root 'src'

function Get-Service-Name {
    try {
        $wc = New-Object Net.WebClient; $wc.Proxy = $null; $wc.Encoding = [Text.Encoding]::UTF8
        return ($wc.DownloadString("$($url)api/health") | ConvertFrom-Json).service
    } catch { return $null }
}
function Stop-WithMessage($msg) { Write-Host ''; Write-Host "  [错误] $msg" -ForegroundColor Red; exit 1 }

Write-Host ''
Write-Host '  ThermoTwin · 电机温度的微分方程模型' -ForegroundColor Cyan
Write-Host '  ------------------------------------------------'

# 0. already running -> just open the page
$svc = Get-Service-Name
if ($svc -eq 'thermotwin') {
    Write-Host "  服务已在运行：$url"
    if (-not $NoBrowser) { Start-Process $url }
    exit 0
}
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) { Stop-WithMessage "端口 $Port 已被其他程序占用，可改用其他端口：start.bat 18766" }

# 1. Python environment (created on first run)
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host '  [1/3] 首次运行：创建 Python 虚拟环境 .venv（需要 Python 3.10）'
    $base = $null
    if (Get-Command py -ErrorAction SilentlyContinue) { & py -3.10 -c "import sys" 2>&1 | Out-Null; if ($LASTEXITCODE -eq 0) { $base = @('py', '-3.10') } }
    if (-not $base -and (Get-Command python -ErrorAction SilentlyContinue)) { $base = @('python') }
    if (-not $base) { Stop-WithMessage '未找到 Python，请先安装 Python 3.10：https://www.python.org/downloads/' }
    $exe = $base[0]; $rest = @($base | Select-Object -Skip 1)
    & $exe @rest -m venv --system-site-packages .venv
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage '创建虚拟环境失败' }
}
& $py -c "import fastapi, uvicorn, torch, scipy, numpy" 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host '  [1/3] 安装 Python 依赖（requirements-lock.txt，首次约需几分钟）'
    & $py -m pip install --disable-pip-version-check -r requirements-lock.txt
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage '依赖安装失败，请检查网络' }
} else { Write-Host '  [1/3] Python 环境就绪' }

# 2. front-end (prebuilt dist is shipped; rebuild only if missing)
if (Test-Path -LiteralPath 'frontend\dist\index.html') { Write-Host '  [2/3] 前端已构建' }
else {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { Stop-WithMessage '缺少 frontend\dist 且未安装 Node.js' }
    Write-Host '  [2/3] 构建前端'
    Push-Location frontend
    try { & npm ci; if ($LASTEXITCODE -ne 0) { throw 'npm ci' }; & npm run build; if ($LASTEXITCODE -ne 0) { throw 'build' } }
    catch { Pop-Location; Stop-WithMessage "前端构建失败：$_" }
    Pop-Location
}

# 3. results + server
if (-not (Test-Path -LiteralPath 'artifacts\inverse\pipeline.json')) { Stop-WithMessage '缺少实验结果 artifacts\inverse\pipeline.json（运行 scripts\project.py pipeline 生成）' }
Write-Host "  [3/3] 启动服务：$url" -ForegroundColor Green
Write-Host '        浏览器会自动打开；关闭本窗口或按 Ctrl+C 停止服务。'
Write-Host ''
if (-not $NoBrowser) {
    $wait = "for(`$i=0;`$i -lt 120;`$i++){try{`$w=New-Object Net.WebClient;`$w.Proxy=`$null;[void]`$w.DownloadString('$($url)api/health');Start-Process '$url';break}catch{Start-Sleep -Milliseconds 500}}"
    Start-Process powershell -WindowStyle Hidden -ArgumentList @('-NoProfile', '-Command', $wait) | Out-Null
}
& $py -m uvicorn thermotwin.server:app --app-dir src --host 127.0.0.1 --port $Port --log-level warning
exit $LASTEXITCODE
