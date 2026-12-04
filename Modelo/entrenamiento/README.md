# Entrenamiento – Detector de defectos IMACASA (modo b)

Scripts para pasar del export de Roboflow a un modelo listo para la API.

| Archivo | Qué hace |
|---|---|
| `preparar_dataset.py` | Agrupa las fotos por machete (por la hora de la foto) y reparte **grupos** en train/val/test (~70/15/15) para que no haya fuga de datos. |
| `entrenar.py` | Entrena YOLO-seg con `single_cls=True` (todas las clases = "defecto"), imgsz 1280 y aumentaciones para pocos datos. |
| `evaluar.py` | Elige el umbral OK/DEFECTO en val, mide en test (por foto y mAP), guarda fotos TP/FP/FN/TN y escribe `model/model_config.json`. |
| `inferencia.py` | Clase `Detector` que devuelve el JSON exacto del contrato `/predict`. La API la puede importar tal cual. |

## 0. Entorno (WSL)
```bash
cd /mnt/c/Users/lilly/Desktop/PBL_Ciclo4_ING_IA/final/entrenamiento
python3 -m venv ~/imacasa && source ~/imacasa/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # debe decir True
```
Si dice False, instala torch con CUDA desde pytorch.org antes de seguir.

## 1. Preparar el dataset
```bash
python preparar_dataset.py --export "../MachetIA 2.v3-3.yolov11.zip" --salida datos_split
```
Revisa `datos_split/split.csv`. Si algún grupo mezcla machetes de forma que te preocupe,
crea un `grupos.csv` (columnas `archivo,grupo`, archivo sin extensión, p. ej. `20261111_103749`)
y vuelve a correr con `--grupos grupos.csv`. Juntar de más está bien; separar de más no.

## 2. Entrenar
```bash
python entrenar.py --data datos_split/data.yaml --nombre exp1
```
- Si sale `CUDA out of memory`: agrega `--batch 2`.
- Resultados en `runs/segment/runs_imacasa/exp1/` (curvas en `results.png`).
- Opcional, para comparar en el reporte: `--modelo yolo26s-seg.pt --nombre exp_yolo26`.

## 3. Evaluar
```bash
python evaluar.py --pesos runs/segment/runs_imacasa/exp1/weights/best.pt --data datos_split/data.yaml --version_modelo v1
```
Genera:
- `model/best.pt` y `model/model_config.json` → **esto se le pasa a Persona 2** junto con `inferencia.py`.
- `evaluacion/metricas.json` → números para el reporte.
- `evaluacion/test_pred/` → fotos con cajas reales (verde) y predichas (rojo).
  Los archivos `FN_*` y `FP_*` son los casos de falla que pide el PDF.

## 4. Probar una foto
```bash
python inferencia.py ../img_IMACASA/20261111_103749.jpg
```

## Notas para el reporte
- Fotos y split: ver `datos_split/split.csv` (grupo y split de cada foto).
- Modo (b): el modelo no distingue el tipo de defecto; las clases originales se conservan en las etiquetas para contar instancias por tipo (sección VIII).
- El umbral se elige en val y se reporta en test, así el número de test no está "hecho a la medida".
