# Expone la API local por un túnel público.
#
# El profesor prueba la URL de forma automatizada y necesita conocerla ANTES de la
# presentación, así que la opción recomendada es una URL FIJA:
#
#   .\scripts\tunnel.ps1 -NgrokUrl https://<tu-dominio>.ngrok-free.app
#
#   Requiere ngrok (https://ngrok.com/download), una cuenta gratuita, el authtoken
#   configurado (`ngrok config add-authtoken <token>`) y el dominio estático gratuito
#   que da el panel de ngrok (Domains). La URL no cambia aunque se reinicie.
#
# Sin parámetros usa Cloudflare Quick Tunnel (sin cuenta), pero la URL
# https://*.trycloudflare.com CAMBIA en cada arranque: solo para pruebas.

param(
    [int]$Port = 8000,
    [string]$NgrokUrl = ""
)

if ($NgrokUrl) {
    if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
        Write-Error "ngrok no está instalado. Descárgalo desde https://ngrok.com/download"
        exit 1
    }
    Write-Host "Túnel FIJO: $NgrokUrl -> http://localhost:$Port" -ForegroundColor Cyan
    ngrok http $Port --url=$NgrokUrl
    exit $LASTEXITCODE
}

if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    Write-Error "cloudflared no está instalado. Descárgalo desde https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    exit 1
}

Write-Host "Abriendo Quick Tunnel hacia http://localhost:$Port ..." -ForegroundColor Cyan
Write-Host "OJO: esta URL cambia en cada arranque. Para la presentación usa -NgrokUrl." -ForegroundColor Yellow
Write-Host "Copia la URL https://*.trycloudflare.com que aparezca abajo." -ForegroundColor Yellow

cloudflared tunnel --url "http://localhost:$Port"
