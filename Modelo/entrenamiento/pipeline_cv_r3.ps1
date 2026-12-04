# Validacion cruzada RONDA 3 - solo mal_prensado, imgsz 1600, copy_paste_mode mixup, batch 2
# Mismos 4 folds que la ronda 2 (se regeneran igual en cv_mp3 para no pisar sus resultados).
# Tras cada fold se evalua ese fold y se compara con la ronda 2.
# Reanudable (last.pt) + proteccion termica. Contador $i, total $NF (PowerShell no distingue mayusculas).
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_cv_r3.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_cv_r3.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8
$NF = 4
$comun = @("--copy_paste", "0.5", "--copy_paste_mode", "mixup", "--mixup", "0.1",
           "--epochs", "60", "--patience", "0", "--imgsz", "1600", "--batch", "2")

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Folds (identicos a la ronda 2)"
python preparar_cv.py --split datos_split_mp --salida cv_mp3 --k $NF --sobremuestreo 3 --negativos_por_tamano
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; Write-Host "Error creando folds" -ForegroundColor Red; return }
Marca "folds_ok"

for ($i = 1; $i -le $NF; $i++) {
    Banner "ETAPA 2/3 - Fold $i de $NF (1600 px, copy_paste mixup)"
    Marca "fold${i}_inicio"
    python termico.py --esperar --gpu_reanudar 65
    python entrenar.py --data "cv_mp3/fold$i/data.yaml" --nombre "cv3_f$i" @comun
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fallo (posible VRAM). Reintentando con --batch 1..." -ForegroundColor Yellow
        $alt = $comun.Clone(); $alt[-1] = "1"
        python entrenar.py --data "cv_mp3/fold$i/data.yaml" --nombre "cv3_f$i" @alt
    }
    if ($LASTEXITCODE -ne 0) { Marca "fold${i}_ERROR"; continue }
    python eval_fold.py --cv cv_mp3 --run "cv3_f$i" --fold $i --imgsz 1600 --comparar cv_mp/oof_scores.csv
    Marca "fold${i}_ok"
}

Banner "ETAPA 3/3 - Resumen ronda 3"
python resumen_cv.py --cv cv_mp3 --prefijo cv3_f --k $NF --pesos last --imgsz 1600
Marca "FIN"
Write-Host ""
Write-Host "Ronda 3 terminada. Puedes cerrar esta ventana." -ForegroundColor Green
