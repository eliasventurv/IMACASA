# Prueba los tres samples contra la API local.
# Uso: .\scripts\demo.ps1 [-BaseUrl http://localhost:8000] [-User inspector] [-Pass 'IMACASA2026!']

param(
    [string]$BaseUrl = "http://localhost:8000",
    [string]$User = "inspector",
    [string]$Pass = "IMACASA2026!"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "== /health (sin auth) ==" -ForegroundColor Cyan
curl.exe -sS "$BaseUrl/health"
Write-Host "`n"

Write-Host "== /info (auth) ==" -ForegroundColor Cyan
curl.exe -sS -u "${User}:${Pass}" "$BaseUrl/info"
Write-Host "`n"

$samples = @(
    "defecto_remache_mal_prensado.jpg",
    "ok_machete_sin_defecto.jpg",
    "falla_abertura_mango_plastico.jpg"
)

foreach ($sample in $samples) {
    $path = Join-Path $root "samples\$sample"
    Write-Host "== /predict $sample ==" -ForegroundColor Cyan
    curl.exe -sS -u "${User}:${Pass}" -F "file=@$path" "$BaseUrl/predict"
    Write-Host "`n"
}

Write-Host "== /stats ==" -ForegroundColor Cyan
curl.exe -sS -u "${User}:${Pass}" "$BaseUrl/stats"
Write-Host ""
