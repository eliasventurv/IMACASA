# Validacion cruzada RONDA 2 - solo mal_prensado, 60 epocas fijas, pesos de la ultima epoca
# 4 folds: cada fold evalua un machete con defecto que el modelo no vio (test queda fuera)
# Reanudable: cada fold continua desde su last.pt. Proteccion termica en termico.py
# OJO: PowerShell no distingue mayusculas en variables; el contador es $i y el total $NF.
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_cv_mp.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_cv_mp.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8
$NF = 4
$comun = @("--copy_paste", "0.5", "--mixup", "0.1", "--epochs", "60", "--patience", "0")

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Dataset solo mal_prensado + 4 folds por machete"
python filtrar_clases.py --origen datos_split --destino datos_split_mp --clases mal_prensado
python preparar_cv.py --split datos_split_mp --salida cv_mp --k $NF --sobremuestreo 3 --negativos_por_tamano
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; Write-Host "Error creando folds" -ForegroundColor Red; return }
Marca "folds_ok"

for ($i = 1; $i -le $NF; $i++) {
    Banner "ETAPA 2/3 - Fold $i de $NF (60 epocas fijas)"
    Marca "fold${i}_inicio"
    python termico.py --esperar --gpu_reanudar 65
    python entrenar.py --data "cv_mp/fold$i/data.yaml" --nombre "cv2_f$i" @comun
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fallo con batch 4. Reintentando con --batch 2..." -ForegroundColor Yellow
        python entrenar.py --data "cv_mp/fold$i/data.yaml" --nombre "cv2_f$i" @comun --batch 2
    }
    if ($LASTEXITCODE -ne 0) { Marca "fold${i}_ERROR" } else { Marca "fold${i}_ok" }
}

Banner "ETAPA 3/3 - Resumen ronda 2 (pesos last.pt, AUC por foto fuera del fold)"
python resumen_cv.py --cv cv_mp --prefijo cv2_f --k $NF --pesos last
Marca "FIN"
Write-Host ""
Write-Host "Ronda 2 terminada. Puedes cerrar esta ventana." -ForegroundColor Green
