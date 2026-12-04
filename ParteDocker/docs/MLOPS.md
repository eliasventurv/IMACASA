# MLOps — IMACASA Vision v1

Este documento describe cómo se versiona, prueba, despliega y monitorea el
modelo de visión, y cómo se reentrena sin romper la API.

## 1. Principios

1. **El contrato no cambia con el modelo.** `inferencia.py` y la API son
   estables; actualizar el modelo es reemplazar `best.pt` + `model_config.json`.
2. **La configuración manda.** `model_config.json` es la única fuente de verdad
   de `mode`, `imgsz`, `conf_threshold`, `model_version` y `data_version`.
   Nadie edita esos valores a mano en el código.
3. **Todo cambio pasa por CI.** Lint + tests de contrato + regresión con los
   tres samples + build de la imagen Docker.
4. **Trazabilidad por predicción.** Cada llamada a `/predict` deja una línea
   JSON con la versión de modelo y de datos que la produjo.

## 2. Versionado

| Artefacto | Dónde | Regla |
|---|---|---|
| Pesos | `model/best.pt` | Se versiona en Git (20 MB). Alternativa: Git LFS. |
| Config | `model/model_config.json` | Se versiona y **no se edita a mano**. |
| Ficha | `model/MODEL_CARD.md` | Se actualiza con cada versión. |
| Registro | `model/registry.json` | Versión en producción, hashes SHA256, métricas. |
| Datos | `Modelo/datos/manifest_MachetIA2_v3.csv` | SHA-256 de cada imagen y etiqueta + split + machete. La huella del manifiesto (`MachetIA2-v3@fadbca7f0b37`) queda en el registro. |
| Código | Git (commit + tag `model-v1`) | Tag por versión desplegada. |

### Procedimiento para publicar `v2`

1. Entrenar y exportar `best.pt` + `model_config.json` nuevos.
2. Calcular SHA256 de ambos archivos.
3. Agregar la versión a `model/registry.json` con estado `staging`.
4. Correr `pytest` (los samples deben seguir dando verdict y conteo correctos;
   si el modelo nuevo mejora, actualizar `samples/resultados_esperados.json`
   **junto con** la justificación en el reporte).
5. Abrir PR: CI construye la imagen y corre el smoke test.
6. Desplegar en staging y comparar contra producción (champion/challenger).
7. Promover a `production` y actualizar el registro.

### De un veredicto a sus versiones

1. La línea del log (`logs/predictions.jsonl`) trae `model_version`, `data_version`,
   `conf_threshold` y el `image_sha256` de la foto.
2. `model/registry.json` traduce `model_version` a los hashes exactos de `best.pt` y
   `model_config.json` y a la huella del manifiesto de datos.
3. El manifiesto lista cada imagen y etiqueta con su hash y su split.

`tests/test_registry.py` corre en CI y falla si los pesos, la config o el manifiesto
cambian sin actualizar el registro.

> **Por qué no DVC/MLflow todavía:** con 141 fotos, un modelo de 20 MB y un solo
> equipo, un manifiesto de hashes + `registry.json` en Git da la misma garantía
> (dado un veredicto, qué datos y qué modelo) sin servidores extra. En el piloto,
> con miles de fotos, se migra a **DVC** con remote en el servidor de planta
> (los mismos hashes pasan a ser los `.dvc`) y a **MLflow Model Registry** para
> los stages `staging`/`production`.

## 3. Integración continua (CI)

`.github/workflows/ci.yml` (en la raíz del repo, corre con `working-directory: ParteDocker`) ejecuta en cada push/PR:

1. `ruff check` y `ruff format --check`.
2. `pytest`: contrato HTTP (`/health`, auth, `/predict`, 400/413/422), regresión
   del modelo contra `samples/resultados_esperados.json`, coherencia del registro
   de modelos (hashes) y zona gris del log.
3. Build de la imagen Docker con cache de GitHub Actions.
4. Smoke test: levanta el contenedor y espera `/health`.

## 4. Despliegue

### Local / demo

```bash
cp .env.example .env
docker compose up --build -d
curl http://localhost:8000/health
```

### Sin downtime (blue-green)

`docker-compose.yml` es la unidad de despliegue. Para producción se documenta
un esquema blue-green con dos servicios (`api-blue`, `api-green`) y un proxy
(Caddy/nginx) que apunta al color sano:

1. Levantar el color inactivo con la imagen nueva.
2. Esperar su healthcheck (`/health`).
3. Cambiar el upstream del proxy al color nuevo.
4. Mantener el color anterior como rollback inmediato.
5. Apagar el color anterior tras la ventana de observación.

Un `deploy/Caddyfile` + `docker-compose.deploy.yml` puede implementar esto sin
cambiar la API; queda como extensión documentada para el piloto.

### Rollback

Como el modelo es un archivo, el rollback es restaurar la versión anterior de
`model/` (tag de Git) y reiniciar el contenedor. El registro conserva hashes para
verificar que se restauró el artefacto correcto.

## 5. Monitoreo

Cada predicción se agrega a `logs/predictions.jsonl`:

```json
{"timestamp":"2026-12-03T21:00:00+00:00","verdict":"DEFECTO","confidence":0.8262,
 "detections_count":2,"image_size":[4080,2296],"inference_ms":416.0,
 "model_version":"v1","data_version":"MachetIA 2 v3 (Roboflow), solo mal_prensado",
 "conf_threshold":0.45,"image_sha256":"…","max_score":0.8262,"revision_manual":false}
```

La interfaz tiene botones **Confirmar / Corregir**: QA registra su decisión con
`POST /feedback`, que se guarda en `logs/feedback.jsonl` con el hash de la foto y la versión del
modelo. Las correcciones son las etiquetas del próximo reentrenamiento, y su tasa es la
señal más directa de degradación.

`GET /stats` (con auth) devuelve totales, OK/DEFECTO, **piezas enviadas a revisión
manual**, confianza media, latencia media y último timestamp.

### Zona gris (revisión manual)

En validación cruzada las fotos OK nunca pasaron de un score de 0.33 y los remaches
detectados quedaron en 0.58 o más. Si una foto sale OK pero su score máximo está
entre `REVIEW_THRESHOLD` (0.20) y el umbral (0.45), el log la marca con
`revision_manual: true` para que QA la revise. El veredicto y el contrato de
`/predict` no cambian.

### Señales de alarma

| Señal | Umbral sugerido | Acción |
|---|---|---|
| Latencia p95 | > 2 s en CPU | Revisar carga / tamaño de imagen |
| Tasa de DEFECTO | Cambio > 2× vs. línea base | Revisar cámara, iluminación o modelo |
| Confianza media | Caída sostenida | Posible drift de dominio |
| Revisión manual | > 5 % de las piezas | El modelo duda más de lo normal: auditar |
| Correcciones de QA | > 10 % de las decisiones | Posible degradación: revisar las fotos corregidas y abrir reentrenamiento |
| Errores 5xx | > 1 % | Revisar logs del contenedor |

### Deriva (drift)

- **De datos:** comparar histogramas de brillo, tamaño y orientación de las fotos
  nuevas contra el set de entrenamiento.
- **De concepto:** muestrear predicciones y etiquetarlas a mano; si la precision
  cae, abrir un ciclo de reentrenamiento.
- **De modelo:** registrar versión por predicción permite comparar antes/después
  de un despliegue.

## 6. Reentrenamiento

### Disparadores

1. Recall en auditoría humana < 0.5 durante dos semanas.
2. Aparición de un defecto nuevo (p. ej. abertura de mango plástico con volumen).
3. Cambio de cámara, lente o iluminación en planta.
4. Deriva detectada en el monitoreo.

### Ciclo

1. **Recolectar**: fotos nuevas en planta, mismo protocolo (machete completo,
   buena luz, teléfono de la estación).
2. **Etiquetar**: un humano etiqueta en Roboflow; doble revisión de una muestra.
3. **Split por machete**, no por foto, para evitar fuga de información.
4. **Entrenar** con el pipeline del equipo de visión (YOLO11s-seg, aumentaciones
   en línea).
5. **Validación cruzada por machete**; elegir umbral en la zona sin falsas
   alarmas.
6. **Evaluar** con el set de test reservado y con los samples de contrato.
7. **Registrar** versión, hashes y métricas en `model/registry.json`.
8. **Champion/challenger**: el modelo nuevo se evalúa en el **test fijo** y corre en
   sombra sobre el mismo tráfico; se compara contra producción antes de promover.
   Regla (`acceptance_gate` en `registry.json`): reemplaza al champion solo si mejora
   el recall por foto sin aumentar FP en el test fijo y no empeora el AUC de la
   validación cruzada por machete.
9. **Promover** con el procedimiento de la sección 2 y monitorear 48 h.

### Ejemplo real de la compuerta: v1 vs v1.1

| | v1 (champion) | v1.1 (challenger) |
|---|---|---|
| Cambio | — | Sin 6 fotos dudosas + umbral de cajas 0.20 |
| Test fijo TP/FN/FP/TN | 1/2/0/19 | 1/2/0/19 |
| Score del remache malo | 0.85 | 0.87 |

**Decisión: se mantiene v1.** El challenger no mejora de forma medible. Queda en el
registro como `rejected_challenger` con sus hashes, listo para reevaluarse.

### Datos necesarios (resumen)

La estimación por defecto está en `docs/ESTIMACION_DATOS.md`. Lo que manda es el
número de **machetes físicos distintos** por tipo de defecto, no el de fotos:
≈ 1 175 machetes (≈ 2 300 fotos) para los cuatro defectos de PC10.

## 7. Seguridad y cumplimiento

- Credenciales por `.env`, nunca en Git (`.env` está ignorado).
- HTTP Basic para demo; en producción se recomienda HTTPS + proxy inverso y
  rotación de credenciales.
- El túnel público es solo para la demo académica; no exponer datos de planta.
- Licencia AGPL-3.0 de Ultralytics: documentar y evaluar licencia comercial si
  el uso trasciende el ámbito académico.
