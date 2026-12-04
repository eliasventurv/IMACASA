# MODELO FINAL v1 - solo mal_prensado, configuracion de la ronda 3
# (1600 px, copy_paste mixup 0.5, mixup 0.1, 60 epocas fijas, batch 2), entrenado con train+val.
# Umbral 0.45 elegido en validacion cruzada (rango sin falsas alarmas 0.34-0.57). Test se usa UNA vez.
# Reanudable (last.pt) + proteccion termica.
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_final.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_final.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Dataset final: train + val (test queda fuera)"
python preparar_final.py --split datos_split_mp --salida final_mp --sobremuestreo 3
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; return }
Marca "datos_ok"

Banner "ETAPA 2/3 - Entrenando modelo final (60 epocas, 1600 px)"
python termico.py --esperar --gpu_reanudar 65
python entrenar.py --data final_mp/data.yaml --nombre final_v1 --copy_paste 0.5 --copy_paste_mode mixup --mixup 0.1 --epochs 60 --patience 0 --imgsz 1600 --batch 2
if ($LASTEXITCODE -ne 0) { Marca "entreno_ERROR"; Write-Host "Error entrenando" -ForegroundColor Red; Marca "FIN_ERROR"; return }
Marca "entreno_ok"

Banner "ETAPA 3/3 - Evaluacion UNICA en test + model/best.pt + model_config.json"
python evaluar.py --pesos runs/segment/runs_imacasa/final_v1/weights/last.pt --data datos_split_mp/data.yaml --imgsz 1600 --umbral 0.45 --origen_umbral "validacion cruzada 4 folds por machete (ronda 3): rango sin falsas alarmas 0.34-0.57" --version_modelo v1 --version_datos "MachetIA 2 v3 (Roboflow), solo mal_prensado"
if ($LASTEXITCODE -ne 0) { Marca "eval_ERROR" } else { Marca "eval_ok" }
Marca "FIN"
Write-Host ""
Write-Host "Modelo final listo. Puedes cerrar esta ventana." -ForegroundColor Green
