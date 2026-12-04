# Model Card — IMACASA Vision v1

## Identificación

| Campo | Valor |
|---|---|
| Nombre | `imacasa-machete-defectos` |
| Versión del modelo | `v1` |
| Versión de datos | `MachetIA 2 v3 (Roboflow), solo mal_prensado` |
| Arquitectura | YOLO11s-seg (segmentación, instancia) |
| Pesos base | `yolo11s-seg.pt` |
| Modo del contrato | `b` (veredicto + cajas, sin etiqueta por detección) |
| Clase detectada | `mal_prensado` (remaches mal prensados en mango de madera) |
| Umbral de confianza | `0.45` |
| Tamaño de inferencia | `imgsz = 1600` |
| Entrenado | 2026-12-03 |
| Pesos | `model/best.pt` (20 MB) |
| SHA256 de `best.pt` | `8af5018f8835a7e6fa3fb918240641c0d152c545b8e11f87c04666de8285cab5` |
| SHA256 de `model_config.json` | `fa1ee2dac07ed8ec6903997e726e0be7980f8684d2a6241fb224acb6147c982d` |
| Runtime | Ultralytics `8.4.177`, PyTorch CPU |
| Licencia del framework | Ultralytics AGPL-3.0 (evaluar licencia comercial si IMACASA lo requiere) |

## Uso previsto

Apoyo a la inspección visual del **mango de machetes de madera** en la estación
PC10 de montaje. El operario sube una foto del machete completo y el sistema
devuelve:

- `verdict`: `OK` o `DEFECTO`.
- `confidence`: score máximo si hay defecto; `1 - score máximo` si no lo hay.
- `detections`: cajas `[x, y, w, h]` en píxeles de la foto original (post-EXIF).

La decisión final **siempre es humana**: con `DEFECTO` la interfaz indica
"Revise el mango completo" porque las cajas pueden no cubrir todos los remaches
malos de la pieza.

## Métricas de test (por foto, umbral 0.45)

| Métrica | Valor |
|---|---:|
| TP | 1 |
| FN | 2 |
| FP | 0 |
| TN | 19 |
| Precision | 1.000 |
| Recall | 0.333 |
| F1 | 0.500 |
| Accuracy | 0.909 |
| mAP50 (cajas) | 0.595 |
| mAP50 (máscaras) | 0.595 |

Validación cruzada por machete (4 folds, ronda 3): **AUC 0.82**, remaches metálicos
**6/7 (86 %)**, **0 falsas alarmas en 104 fotos OK**, AUC 0.99 en el subconjunto
metálico. El umbral 0.45 proviene de esa validación (rango sin falsas alarmas
0.34–0.57).

## Limitaciones conocidas

- Solo detecta **remaches mal prensados en mango de madera**.
- **No detecta** abertura de mango plástico, orificios vacíos ni desvío de mango.
  La foto `falla_abertura_mango_plastico.jpg` sale `OK` y es un falso negativo
  documentado (solo 4 ejemplos en el dataset).
- Recall bajo en test (0.333): puede dejar pasar piezas defectuosas; el sistema
  es un apoyo, no un reemplazo del inspector.
- Fotos con poca luz, desenfoque o remaches ocluidos degradan la detección.
- Entrenado con un solo teléfono (Galaxy A24) y una sola planta; puede no
  generalizar a otras cámaras o condiciones de iluminación.

## Sesgos y consideraciones

- El dataset está desbalanceado hacia piezas OK; las métricas priorizan no dar
  falsas alarmas sobre detectar todos los defectos.
- El modelo no debe usarse para decidir sobre seguridad del operario.

## Reproducibilidad

- `model/model_config.json` es la fuente de verdad del umbral, `imgsz`, versión y
  métricas. **No editar a mano.**
- Para actualizar el modelo basta reemplazar `best.pt` y `model_config.json`; el
  código de la API no cambia.
- Los tests `tests/test_model_contract.py` comparan verdict y número de
  detecciones contra `samples/resultados_esperados.json`.

## Contacto

Equipo PC10 — IMACASA Vision. Curso Ingeniería de la IA, KEY Institute.
