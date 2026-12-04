# Expone la API local con Cloudflare Quick Tunnel (sin cuenta).
# Requiere cloudflared: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
# Uso: .\scripts\tunnel.ps1 [-Port 8000]

param(
    [int]$Port = 8000
)

if (-not (Get-Command cloudflared -ErrorAction SilentlyContinue)) {
    Write-Error "cloudflared no está instalado. Descárgalo desde https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
    exit 1
}

Write-Host "Abriendo túnel público hacia http://localhost:$Port ..." -ForegroundColor Cyan
Write-Host "Copia la URL https://*.trycloudflare.com que aparezca abajo." -ForegroundColor Yellow

cloudflared tunnel --url "http://localhost:$Port"
