# IMACASA Vision — API de inferencia (PC10)

Servicio Docker de inspección visual de machetes para la estación **PC10** de
IMACASA. Integra el modelo **YOLO11s-seg v1** (modo **b**) y expone una API HTTP
con autenticación básica, más una interfaz mínima para la demo.

- Modelo: `model/best.pt` + `model/model_config.json` (versión `v1`).
- Detecta: **remaches mal prensados en mangos de madera**.
- No detecta: abertura de mango plástico, orificios vacíos ni desvío de mango.
- El veredicto es un **apoyo**: con `DEFECTO`, el operario revisa el mango completo.

## Arranque rápido

```bash
cp .env.example .env
docker compose up --build -d
curl http://localhost:8000/health
```

Abrir <http://localhost:8000> y entrar con las credenciales de `.env`
(las que pongan en `AUTH_USER` / `AUTH_PASS`).

La primera construcción tarda varios minutos (torch CPU + ultralytics). El
arranque del contenedor tarda unos segundos porque el modelo se carga y se
calienta una sola vez.

## Endpoints

| Método | Ruta | Auth | Descripción |
|---|---|---|---|
| `GET` | `/health` | No | Estado del servicio. `{"status":"ok"}` |
| `GET` | `/info` | Basic | Metadatos del modelo y la estación. |
| `POST` | `/predict` | Basic | Multipart `file` con la foto. Devuelve el contrato. |
| `GET` | `/stats` | Basic | Resumen: totales, tasa de defecto, revisión manual y decisiones de QA. |
| `POST` | `/feedback` | Basic | QA confirma o corrige un veredicto (JSON). Se guarda en `logs/feedback.jsonl`. |
| `GET` | `/docs` | No | OpenAPI interactivo. |
| `GET` | `/` | No | Interfaz mínima de demo. |

### Ejemplo `/info`

```json
{
  "team": "Equipo PC10 - IMACASA Vision",
  "station": "PC10",
  "version": "1.0.0",
  "mode": "b",
  "model": "v1",
  "base_model": "yolo11s-seg.pt",
  "data_version": "MachetIA 2 v3 (Roboflow), solo mal_prensado",
  "conf_threshold": 0.45,
  "trained_on": "2026-12-03",
  "timestamp": "2026-12-03T21:00:00+00:00"
}
```

### Ejemplo `/predict`

```bash
curl -u "$AUTH_USER:$AUTH_PASS" \
  -F "file=@samples/defecto_remache_mal_prensado.jpg" \
  http://localhost:8000/predict
```

```json
{
  "verdict": "DEFECTO",
  "confidence": 0.8262,
  "mode": "b",
  "detections": [
    {"bbox": [782.1, 760.9, 91.8, 80.9], "score": 0.8262},
    {"bbox": [1385.7, 807.4, 92.6, 86.2], "score": 0.8012}
  ],
  "image_size": [4080, 2296],
  "inference_ms": 416.0
}
```

Contrato modo **b**: `detections` usa `bbox = [x, y, w, h]` en píxeles de la foto
original (ya corregida la rotación EXIF) y **no incluye `label`** (eso es modo c).
`confidence` es el score máximo si hay defecto, o `1 - score máximo` si no lo hay.

### Códigos de error

| Código | Causa |
|---|---|
| `400` | Archivo vacío o que no es una imagen válida. |
| `401` | Credenciales ausentes o incorrectas. |
| `413` | Archivo mayor a `MAX_UPLOAD_BYTES` (10 MB por defecto). |
| `422` | Falta el campo `file` en el formulario. |
| `500` | Fallo controlado de inferencia (se registra en logs). |

## Configuración (`.env`)

| Variable | Default | Notas |
|---|---|---|
| `AUTH_USER` / `AUTH_PASS` | `change_me` / `change_me` | Obligatorio definirlos en `.env`; nunca subir credenciales reales. |
| `TEAM_NAME` | `Equipo PC10 - IMACASA Vision` | Aparece en `/info`. |
| `STATION` | `PC10` | Aparece en `/info`. |
| `APP_VERSION` | `1.0.0` | Aparece en `/info`. |
| `MODEL_MODE` | `b` | Debe coincidir con `model_config.json`. |
| `MODEL_PATH` | `/app/model/best.pt` | Dentro del contenedor. |
| `MODEL_CONFIG_PATH` | `/app/model/model_config.json` | Dentro del contenedor. |
| `MAX_UPLOAD_BYTES` | `10485760` | 10 MB. |
| `LOG_PATH` | `/app/logs/predictions.jsonl` | Trazabilidad. |
| `FEEDBACK_LOG_PATH` | `logs/feedback.jsonl` | Decisiones de QA (etiquetas para reentrenar). |
| `REVIEW_THRESHOLD` | `0.20` | Un OK con score mayor o igual se marca para revisión manual. |
| `PORT` | `8000` | Puerto publicado por Compose. |

> **No cambiar** `conf_threshold` ni `imgsz`: salen de la validación cruzada y
> viven en `model/model_config.json`. Tampoco agregar `tile`.

## Estructura

```text
ParteDocker/
├─ app/
│  ├─ main.py                 # FastAPI: /health, /info, /predict, /stats, UI
│  ├─ config.py               # Variables de entorno
│  ├─ auth.py                 # HTTP Basic
│  ├─ schemas.py              # Contratos Pydantic
│  ├─ monitoring.py           # Log JSONL + resumen
│  ├─ inference/
│  │  ├─ inferencia.py        # Detector del equipo de visión (sin cambios de lógica)
│  │  └─ service.py           # Carga única + lock (modelo no thread-safe)
│  └─ static/                 # Interfaz mínima (HTML/CSS/JS, sin build)
├─ model/
│  ├─ best.pt                 # Pesos v1
│  ├─ model_config.json       # Fuente de verdad (no editar)
│  ├─ MODEL_CARD.md           # Ficha del modelo
│  └─ registry.json           # Registro de versiones y hashes
├─ samples/                   # 3 fotos de prueba + resultados esperados
├─ tests/                     # Contrato HTTP + regresión del modelo
├─ docs/                      # Demo y MLOps
├─ scripts/                   # build, run, demo, tunnel
├─ Dockerfile
├─ docker-compose.yml
└─ requirements.txt / requirements-dev.txt
```

## Desarrollo y pruebas

Con Python 3.13 y dependencias instaladas:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
pytest -q
```

Si `import ultralytics` falla por `libGL` en Linux:

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

Los tests cargan el modelo real una sola vez y verifican:

- `/health` sin auth y `/info`, `/predict`, `/stats` con auth.
- Contrato modo b (bbox de 4 floats, sin `label`).
- Los tres samples contra `samples/resultados_esperados.json`
  (se comparan veredicto y número de detecciones; `inference_ms` varía).
- Imagen inválida (`400`), archivo vacío (`400`), archivo > 10 MB (`413`),
  formulario sin `file` (`422`).

## Demo y túnel

```powershell
.\scripts\demo.ps1     # prueba los 3 samples contra la API local
.\scripts\tunnel.ps1   # Cloudflare Quick Tunnel
```

Guion completo en [`docs/DEMO.md`](docs/DEMO.md).

## MLOps

Versionado, CI/CD, despliegue blue-green, monitoreo y reentrenamiento están en
[`docs/MLOPS.md`](docs/MLOPS.md). La ficha del modelo está en
[`model/MODEL_CARD.md`](model/MODEL_CARD.md).

## Rendimiento y límites

- CPU: ~0.4 s por foto de 4080×2296; GPU: ~0.1 s.
- Métricas de test: precision 1.0, recall 0.333, F1 0.5, accuracy 0.909.
- Validación cruzada: AUC 0.82; remaches metálicos 6/7 (86 %); 0 falsas alarmas
  en 104 piezas OK.
- **Falla conocida:** abertura de mango plástico → el modelo devuelve `OK`.
  Es un falso negativo documentado y aceptado para esta entrega.
- Licencia del framework: Ultralytics **AGPL-3.0**.
