$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDir = Join-Path $RepoRoot "frontend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"

Write-Host "=== Starting Pipe Local AI Video Translation Stack ===" -ForegroundColor Cyan

# Clean up any stale backend process still holding port 8000 so fresh routes always load
$stale = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
foreach ($pidToStop in $stale) {
    if ($pidToStop -and $pidToStop -gt 0) {
        Write-Host "Stopping stale backend process (PID $pidToStop) on port 8000..." -ForegroundColor Yellow
        Stop-Process -Id $pidToStop -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "1. Starting FastAPI Backend + Auto-Starting GPU Worker on http://127.0.0.1:8000 ..."
$env:AUTO_START_WORKER = "true"
$backendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $BackendDir `
    -PassThru -NoNewWindow

Write-Host "2. Starting React Dashboard on http://127.0.0.1:5173 (Tailscale LAN enabled on 0.0.0.0:5173)..."
$frontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "0.0.0.0" `
    -WorkingDirectory $FrontendDir `
    -PassThru -NoNewWindow

Write-Host "3. Waiting for services to come online..."
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if ($ready) {
    Write-Host "Opening http://127.0.0.1:5173 in your browser..." -ForegroundColor Green
    Start-Process "http://127.0.0.1:5173"
} else {
    Write-Host "Services are still starting; open http://127.0.0.1:5173 manually in a moment." -ForegroundColor Yellow
}

Write-Host "Press Ctrl+C to stop Backend, GPU Worker, and Frontend." -ForegroundColor DarkGray
try {
    Wait-Process -Id $backendProc.Id, $frontendProc.Id
} finally {
    if ($backendProc -and -not $backendProc.HasExited) { Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue }
    if ($frontendProc -and -not $frontendProc.HasExited) { Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue }
}
