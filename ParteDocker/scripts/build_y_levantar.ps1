# Construye la imagen y levanta el contenedor, mostrando el progreso.
# Uso: .\scripts\build_y_levantar.ps1
$ErrorActionPreference = "Continue"
$host.UI.RawUI.WindowTitle = "IMACASA Docker build"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$dockerBin = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin"
if (-not (Get-Command docker -ErrorAction SilentlyContinue) -and (Test-Path $dockerBin)) {
    $env:Path = "$dockerBin;$env:Path"
}

Write-Host "=== [1/3] Construyendo imagen (torch CPU + ultralytics; la primera vez tarda varios minutos) ===" -ForegroundColor Cyan
docker compose build --progress plain
if ($LASTEXITCODE -ne 0) { Write-Host "=== FALLO el build ===" -ForegroundColor Red; exit 1 }

Write-Host "=== [2/3] Levantando contenedor ===" -ForegroundColor Cyan
docker compose up -d
if ($LASTEXITCODE -ne 0) { Write-Host "=== FALLO al levantar ===" -ForegroundColor Red; exit 1 }

Write-Host "=== [3/3] Esperando /health ===" -ForegroundColor Cyan
$port = (Select-String -Path .env -Pattern '^PORT=(\d+)' -ErrorAction SilentlyContinue).Matches.Groups[1].Value
if (-not $port) { $port = 8000 }
for ($i = 0; $i -lt 60; $i++) {
    try {
        $r = Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 3
        Write-Host "=== LISTO: http://localhost:$port ($($r.status)) ===" -ForegroundColor Green
        exit 0
    } catch { Start-Sleep 3 }
}
Write-Host "=== El contenedor no respondió /health; revisa: docker compose logs ===" -ForegroundColor Red
exit 1
