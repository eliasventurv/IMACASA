# MODELO FINAL v1.1 - igual que v1 (ronda 3: 1600 px, copy_paste mixup, 60 epocas, batch 2, umbral 0.45)
# pero SIN las 6 fotos dudosas (orificios vacios, machete 104903-104937) y con umbral de cajas 0.20
# (experimento_v11: 17/19 remaches marcados vs 16/19, 0 cajas sobrantes). No pisa el v1.
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_final_v11.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_final_v11.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

Banner "ETAPA 1/3 - Dataset v1.1: train + val SIN fotos dudosas (test queda fuera)"
python preparar_final.py --split datos_split_mp --salida final_mp_v11 --sobremuestreo 3 --excluir 20261111_104903 20261111_104913 20261111_104919 20261111_104923 20261111_104930 20261111_104937
if ($LASTEXITCODE -ne 0) { Marca "FIN_ERROR"; return }
Marca "datos_ok"

Banner "ETAPA 2/3 - Entrenando modelo v1.1 (60 epocas, 1600 px)"
python termico.py --esperar --gpu_reanudar 65
python entrenar.py --data final_mp_v11/data.yaml --nombre final_v11 --copy_paste 0.5 --copy_paste_mode mixup --mixup 0.1 --epochs 60 --patience 0 --imgsz 1600 --batch 2
if ($LASTEXITCODE -ne 0) { Marca "entreno_ERROR"; Write-Host "Error entrenando" -ForegroundColor Red; Marca "FIN_ERROR"; return }
Marca "entreno_ok"

Banner "ETAPA 3/3 - Evaluacion UNICA en test -> model_v1.1/"
python evaluar.py --pesos runs/segment/runs_imacasa/final_v11/weights/last.pt --data datos_split_mp/data.yaml --imgsz 1600 --umbral 0.45 --umbral_cajas 0.20 --origen_umbral "validacion cruzada 4 folds por machete (ronda 3): rango sin falsas alarmas 0.34-0.57; umbral de cajas 0.20 por experimento_v11" --version_modelo v1.1 --version_datos "MachetIA 2 v3 (Roboflow), solo mal_prensado, sin 6 fotos dudosas (orificios vacios)" --dir_modelo model_v1.1 --salida evaluacion_v1.1 --notas "Detecta remaches metalicos mal prensados en mangos de madera. No detecta abertura de mango plastico, orificios vacios (dudosos) ni desvio de mango."
if ($LASTEXITCODE -ne 0) { Marca "eval_ERROR" } else { Marca "eval_ok" }
Marca "FIN"
Write-Host ""
Write-Host "Modelo v1.1 listo. Puedes cerrar esta ventana." -ForegroundColor Green
