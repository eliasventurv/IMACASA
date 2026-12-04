# Experimento v1.1 (sin reentrenar): TTA y umbral de cajas con los modelos de la ronda 3
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")
$env:PYTHONUNBUFFERED = "1"
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "  EXPERIMENTO v1.1 - TTA y umbral de cajas (modelos ronda 3)   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
python termico.py --esperar --gpu_reanudar 65
python experimento_v11.py
"FIN $(Get-Date -Format s)" | Out-File (Join-Path $PSScriptRoot "estado_exp_v11.txt") -Encoding utf8
Write-Host "Experimento terminado. Puedes cerrar esta ventana." -ForegroundColor Green
