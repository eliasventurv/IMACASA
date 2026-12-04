# Prueba los tres samples contra la API local.
# Uso: .\scripts\demo.ps1 [-BaseUrl http://localhost:8000] [-User <usuario>] [-Pass <contraseña>]
# Sin -User/-Pass toma AUTH_USER y AUTH_PASS del archivo .env.

param(
    [string]$BaseUrl = "http://localhost:8000",
    [string]$User = "",
    [string]$Pass = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not $User -or -not $Pass) {
    $envFile = Join-Path $root ".env"
    if (-not (Test-Path $envFile)) {
        Write-Error "Pasa -User y -Pass o crea .env a partir de .env.example"
        exit 1
    }
    foreach ($line in Get-Content $envFile) {
        if ($line -match '^\s*AUTH_USER=(.*)$' -and -not $User) { $User = $Matches[1].Trim() }
        if ($line -match '^\s*AUTH_PASS=(.*)$' -and -not $Pass) { $Pass = $Matches[1].Trim() }
    }
}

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
