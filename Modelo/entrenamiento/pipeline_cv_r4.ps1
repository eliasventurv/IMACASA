# Validacion cruzada RONDA 4 - MOSAICOS 1280 px a resolucion nativa (solo mal_prensado)
# Mismos 4 folds por machete que la ronda 3. Entrena con mosaicos; evalua sobre la FOTO COMPLETA
# cortandola en mosaicos (inferencia.py, tile=1280) y compara con la ronda 3.
# 40 epocas fijas (hay ~3x mas imagenes por epoca que antes), copy_paste mixup, batch 4.
# Reanudable (last.pt) + proteccion termica. Contador $i, total $NF.
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_cv_r4.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_cv_r4.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8
$NF = 4
$comun = @("--copy_paste", "0.5", "--copy_paste_mode", "mixup", "--mixup", "0.1",
           "--epochs", "40", "--patience", "0", "--imgsz", "1280", "--batch", "4")

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Cortar fotos en mosaicos de 1280 px y armar los 4 folds"
if (-not (Test-Path "datos_mosaicos/mosaicos.csv")) {
    python preparar_mosaicos.py --split datos_split_mp --salida datos_mosaicos --tile 1280
    if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; Write-Host "Error creando mosaicos" -ForegroundColor Red; return }
}
python preparar_cv_mosaicos.py --mosaicos datos_mosaicos --folds cv_mp3/folds.csv --salida cv_tiles
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; Write-Host "Error creando folds" -ForegroundColor Red; return }
Marca "folds_ok"

for ($i = 1; $i -le $NF; $i++) {
    Banner "ETAPA 2/3 - Fold $i de $NF (mosaicos 1280 px)"
    Marca "fold${i}_inicio"
    python termico.py --esperar --gpu_reanudar 65
    python entrenar.py --data "cv_tiles/fold$i/data.yaml" --nombre "cv4_f$i" @comun
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fallo (posible VRAM). Reintentando con --batch 2..." -ForegroundColor Yellow
        $alt = $comun.Clone(); $alt[-1] = "2"
        python entrenar.py --data "cv_tiles/fold$i/data.yaml" --nombre "cv4_f$i" @alt
    }
    if ($LASTEXITCODE -ne 0) { Marca "fold${i}_ERROR"; continue }
    python eval_fold.py --cv cv_mp3 --run "cv4_f$i" --fold $i --imgsz 1280 --tile 1280 --comparar cv_mp3/oof_scores.csv --salida cv_tiles
    Marca "fold${i}_ok"
}

Banner "ETAPA 3/3 - Resumen ronda 4 (foto completa con mosaicos)"
python resumen_cv.py --cv cv_mp3 --prefijo cv4_f --k $NF --pesos last --imgsz 1280 --tile 1280 --salida cv_tiles
Marca "FIN"
Write-Host ""
Write-Host "Ronda 4 terminada. Puedes cerrar esta ventana." -ForegroundColor Green
