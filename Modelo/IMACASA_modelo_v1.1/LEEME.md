# IMACASA – Modelo v1.1 (detector de defectos, modo b)

**Cambios respecto a v1:** (1) reentrenado SIN las 6 fotos dudosas de orificios vacíos; (2) `box_threshold` 0.20: con veredicto DEFECTO se muestran también cajas con score ≥ 0.20 (en validación cruzada marca 17/19 remaches malos en vez de 16/19, sin cajas falsas). El veredicto sigue con `conf_threshold` 0.45 (0 falsas alarmas). Para pasar de v1 a v1.1 basta con reemplazar `model/` **e `inferencia.py`** (el nuevo entiende `box_threshold`). El código de la API no cambia.

| Carpeta / archivo | Para quién | Qué es |
|---|---|---|
| `model/best.pt` | Persona 2 | El modelo (YOLO11s-seg, 20 MB) |
| `model/model_config.json` | Persona 2 | Umbral, imgsz, versión y métricas (NO editar a mano) |
| `inferencia.py` | Persona 2 | Clase `Detector`: devuelve el JSON exacto de `/predict` |
| `requirements.txt` | Persona 2 | Dependencias del modelo |
| `samples/` | Persona 2 y presentación | 3 fotos de prueba (OK, defecto, falla) + resultados esperados |
| `resultados/` | Persona 3 | Métricas, validación cruzada, split y fotos anotadas → ver `resultados/RESULTADOS.md` |

Para cambiar de modelo en el futuro basta con reemplazar `best.pt` y `model_config.json`. El código no cambia.

---

## Guía para la API (Persona 2)

### Dependencias
```
ultralytics==8.4.177   (instala torch)
pillow
numpy
```
En Docker (sin GPU) conviene torch CPU para que la imagen no pese ~2 GB extra:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Si da error de libGL al importar ultralytics: `apt-get install -y libgl1 libglib2.0-0`

### Uso en FastAPI
```python
from fastapi import FastAPI, UploadFile, File
from inferencia import Detector
import threading

app = FastAPI()
det = Detector("model/best.pt", "model/model_config.json")   # UNA vez al arrancar (tarda unos segundos)
lock = threading.Lock()                                     # el modelo no es thread-safe

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    datos = await file.read()
    with lock:
        return det.predecir(datos)                          # ya devuelve el dict del contrato
```
`predecir()` acepta bytes, una ruta o una imagen PIL. Corrige sola la rotación EXIF de las fotos del celular.

### Lo que devuelve (contrato modo b)
```json
{
  "verdict": "DEFECTO",
  "confidence": 0.8654,
  "mode": "b",
  "detections": [{"bbox": [782.1, 760.9, 91.8, 80.9], "score": 0.8654}],
  "image_size": [4080, 2296],
  "inference_ms": 416.0
}
```
- `verdict`: `"OK"` | `"DEFECTO"`
- `confidence`: con DEFECTO, el score máximo; con OK, 1 − score máximo
- `bbox`: `[x, y, w, h]` en píxeles de la foto original (esquina superior izquierda, ancho, alto)
- Sin campo `label`: eso es solo del modo c.

### Para `/info`
Leer `model/model_config.json`: `model_version` ("v1.1"), `base_model` ("yolo11s-seg.pt"), `mode` ("b"),
`conf_threshold` (0.45) y `data_version`.

### Rendimiento
- CPU: ~0.4 s por foto (foto completa de 4080×2296). GPU: ~0.1 s.
- La primera predicción no es lenta: el constructor ya hace el calentamiento.
- Las fotos del celular pesan 1–3 MB: el límite de subida debe ser de al menos 10 MB.

### Prueba de contrato (con `samples/`)
| Foto | Esperado |
|---|---|
| `defecto_remache_mal_prensado.jpg` | DEFECTO, 2 detecciones |
| `ok_machete_sin_defecto.jpg` | OK, 0 detecciones |
| `falla_abertura_mango_plastico.jpg` | OK (falla conocida del modelo, está bien que salga así) |

Comparar `verdict` y número de detecciones con `samples/resultados_esperados.json`
(`inference_ms` no se compara porque varía).

### Qué detecta y qué no (para la interfaz y la demo)
- ✅ Remaches mal prensados en mangos de madera (86 % detectados, 0 falsas alarmas).
- ❌ Abertura de mango plástico, orificios vacíos y desvío de mango: límites documentados.
- Con DEFECTO, las cajas marcan dónde está el problema, pero pueden no marcar **todos** los remaches
  malos de la pieza. En la interfaz conviene un texto tipo "Revise el mango completo".

### No tocar
- `conf_threshold`, `box_threshold` e `imgsz`: salen de la validación cruzada. Si se cambian, las métricas del reporte dejan de valer.
- `"tile"` en el config: no agregarlo (los mosaicos multiplican el tiempo en CPU por 4–5).
