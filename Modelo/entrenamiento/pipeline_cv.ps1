# Validacion cruzada por grupos (5 folds) - IMACASA
# Reanudable: cada fold continua desde su last.pt. Proteccion termica en termico.py
# Configuracion de exp2_aug: sobremuestreo x3, copy_paste 0.5, mixup 0.1
# OJO: PowerShell no distingue mayusculas en variables ($k == $K); el contador es $i.
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_cv.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_cv.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8
$K = 5

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Crear folds por grupo de machete (test queda fuera)"
python preparar_cv.py --split datos_split --k $K --sobremuestreo 3
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; Write-Host "Error creando folds" -ForegroundColor Red; return }
Marca "folds_ok"

for ($i = 1; $i -le $K; $i++) {
    Banner "ETAPA 2/3 - Fold $i de $K (reanuda si hay last.pt; omite si ya termino)"
    Marca "fold${i}_inicio"
    python termico.py --esperar --gpu_reanudar 65
    python entrenar.py --data "cv/fold$i/data.yaml" --nombre "cv_f$i" --copy_paste 0.5 --mixup 0.1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fallo con batch 4. Reintentando con --batch 2..." -ForegroundColor Yellow
        python entrenar.py --data "cv/fold$i/data.yaml" --nombre "cv_f$i" --copy_paste 0.5 --mixup 0.1 --batch 2
    }
    if ($LASTEXITCODE -ne 0) { Marca "fold${i}_ERROR" } else { Marca "fold${i}_ok" }
}

Banner "ETAPA 3/3 - Resumen: metricas por fold + metrica por foto fuera del fold"
python resumen_cv.py --cv cv --prefijo cv_f --k $K
Marca "FIN"
Write-Host ""
Write-Host "Validacion cruzada terminada. Puedes cerrar esta ventana." -ForegroundColor Green
