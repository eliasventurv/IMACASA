# Pipeline de entrenamiento IMACASA (Windows nativo)
# Etapa 1: preparar dataset | Etapa 2: exp1_base | Etapa 3: exp2_aug | Etapa 4: resumen
# Uso:  powershell -NoExit -ExecutionPolicy Bypass -File pipeline_entrenamiento.ps1

Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "desactivar_quickedit.ps1")   # evita que un clic congele la ventana
$env:PYTHONUNBUFFERED = "1"
$estado = Join-Path $PSScriptRoot "estado_pipeline.txt"
"inicio $(Get-Date -Format s)" | Out-File $estado -Encoding utf8

function Banner($t) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $t   [$(Get-Date -Format 'HH:mm:ss')]" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}
function Marca($t) { "$t $(Get-Date -Format s)" | Out-File $estado -Append -Encoding utf8 }

function Entrenar($nombre, $extra) {
    python entrenar.py --data datos_split/data.yaml --nombre $nombre @extra
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Fallo con batch 4 (posible falta de VRAM). Reintentando con --batch 2..." -ForegroundColor Yellow
        Marca "$nombre reintento_batch2"
        python entrenar.py --data datos_split/data.yaml --nombre $nombre --batch 2 @extra
    }
    $script:rc = $LASTEXITCODE
}

# ---- Etapa 1
Banner "ETAPA 1/4 - Preparar dataset (split por machete)"
Marca "etapa1_inicio"
python preparar_dataset.py --export "../MachetIA 2.v3-3.yolov11.zip" --salida datos_split
if ($LASTEXITCODE -ne 0) { Marca "etapa1_ERROR"; Write-Host "Error preparando dataset" -ForegroundColor Red; Marca "FIN_ERROR"; return }
Marca "etapa1_ok"

# ---- Etapa 2
Banner "ETAPA 2/4 - Entrenamiento exp1_base (aumentacion base)"
Marca "etapa2_inicio"
Entrenar "exp1_base" @()
if ($rc -ne 0) { Marca "etapa2_ERROR" } else { Marca "etapa2_ok" }

# ---- Etapa 3
Banner "ETAPA 3/4 - Entrenamiento exp2_aug (sobremuestreo x3, copy_paste 0.5, mixup 0.1)"
Marca "etapa3_inicio"
Entrenar "exp2_aug" @("--sobremuestreo", "3", "--copy_paste", "0.5", "--mixup", "0.1")
if ($rc -ne 0) { Marca "etapa3_ERROR" } else { Marca "etapa3_ok" }

# ---- Etapa 4
Banner "ETAPA 4/4 - Resumen (mejor epoca de cada corrida, metricas en val)"
python resumen_corridas.py
Marca "FIN"
Write-Host ""
Write-Host "Pipeline terminado. Puedes cerrar esta ventana." -ForegroundColor Green
