# Resultados del modelo – para el reporte (Persona 3)

## Datos
- 141 fotos etiquetadas (Roboflow "MachetIA 2" v3), tomadas en planta el 2026-11-11 con un Galaxy A24.
- Defectos etiquetados: `mal_prensado` 38 instancias (18 fotos), `desvio_de_mango` 11 instancias (10 fotos).
- **Split por machete, no por foto** (fotos agrupadas por hora de captura) → `split_por_machete.csv`:

| Split | Fotos | Con defecto |
|---|---|---|
| train | 97 | 20 |
| val | 22 | 4 |
| test | 22 | 4 |

## Método
YOLO11s-seg, una sola clase "defecto" (modo b), polígonos para poder usar *copy-paste*.
Aumentaciones en línea (no se crean archivos): copy-paste 0.5 (modo mixup: pega defectos de otra
foto), mixup 0.1, mosaic, rotación ±10°, traslación, escala ±50 %, volteos y brillo/saturación
(el tono no se toca porque el color del mango importa). Fotos con defecto repetidas ×3 en train.

## Evolución (validación cruzada por machete, carpeta `validacion_cruzada/`)
Métrica principal: **AUC por foto con predicciones fuera del fold** (cada foto la predice un modelo
que nunca vio ese machete). 0.5 = azar, 1.0 = perfecto.

| Ronda | Cambio | AUC | Hallazgo |
|---|---|---|---|
| Inicial | 2 clases, split fijo | — | train mAP50 0.92 vs val 0.00: **sobreajuste** |
| 1 | Validación cruzada (5 folds) | 0.52 | Desvío de mango: **0 de 9** detectados. La elección del "mejor" checkpoint con un val de 4 defectos es aleatoria |
| 2 | Solo `mal_prensado`, 60 épocas fijas | 0.76 | Remaches metálicos de tamaño normal: AUC 0.97–1.0 |
| 3 | + resolución 1600 px, copy-paste mixup | **0.82** | **Modelo final.** Umbral 0.34–0.57 → 0 falsas alarmas |
| 4 | Mosaicos a resolución nativa | 0.79 | +1 detección, pero ~4–5× más lento y no rescata los casos difíciles → descartado |

## Desempeño final (ronda 3, por foto, machetes no vistos)
| Cómo se cuenta | Defectos | Detectados (umbral 0.45) | Falsas alarmas | AUC |
|---|---|---|---|---|
| Todo `mal_prensado` | 15 | 7 (47 %) | **0 / 104** | 0.82 |
| Sin orificios dudosos | 9 | 6 (67 %) | 0 / 104 | 0.86 |
| **Solo remache metálico** | 7 | **6 (86 %)** | **0 / 104** | **0.99** |

## Compuerta champion/challenger aplicada: v1 (champion) vs v1.1 (challenger)
Se entrenó un **v1.1** con la misma receta, pero **sin las 6 fotos dudosas** (orificios vacíos) y con
**umbral de cajas 0.20** cuando el veredicto es DEFECTO (`validacion_cruzada/experimento_v11_umbral_cajas.json`:
en validación cruzada marcaba 17/19 remaches malos en vez de 16/19, sin cajas falsas). También se probó
TTA y se descartó: Ultralytics no lo aplica en modelos de segmentación.

Comparación en el **mismo conjunto de test fijo** (22 fotos):

| | v1 (champion) | v1.1 (challenger) |
|---|---|---|
| TP / FN / FP / TN | 1 / 2 / 0 / 19 | 1 / 2 / 0 / 19 |
| Score del remache malo | 0.85 | 0.87 |
| Foto OK con el score más alto | 0.03 | 0.00 |
| Cajas en la foto de muestra | 2 de 3 | 2 de 3 |

**Decisión: se mantiene v1.** El challenger no supera al champion en el test fijo (mismas detecciones,
mismas fallas); las diferencias de score son mínimas. Es un ejemplo real de la compuerta de aceptación
de la política de reentrenamiento: un modelo nuevo solo reemplaza al de producción si mejora de forma
medible en el conjunto fijo. Los pesos de v1.1 se conservan versionados.

## Test (usado UNA sola vez, modelo v1 entrenado con train+val) → `metricas_test.json`
| TP | FN | FP | TN | Precisión | Recall | mAP50 cajas | Tiempo |
|---|---|---|---|---|---|---|---|
| 1 | 2 | **0** | 19 | **1.00** | 0.33 | 0.595 | ~0.1 s GPU / ~0.4 s CPU |

- TP: `20261111_104630`, remaches mal prensados (score 0.85). Marca 2 de los 3 remaches con la caja
  en el lugar correcto (IoU 0.78 y 0.60).
- FN: `20261111_104247` y `20261111_103749`, ambos **abertura de mango plástico** (score 0.00).
- Fotos anotadas en `test_fotos_anotadas/`: verde = etiqueta real, rojo = predicción; el prefijo
  TP/FN/FP/TN indica el resultado.

## Casos de falla y su causa (para la sección de demo honesto)
| Caso | Resultado | Causa |
|---|---|---|
| Abertura de mango plástico | 0 de 4 | Solo 4 ejemplos de 2 machetes: apariencia distinta al remache, sin datos para aprenderla |
| Orificio vacío en madera | 0 de 5 (dudoso) | 1 solo machete. **Dudoso**: en una foto no se distingue un orificio de diseño de un remache faltante → requiere criterio de IMACASA |
| Desvío de mango | 0 de 9 | Defecto **geométrico** (ángulo mango/hoja), no de textura; 11 ejemplos. Excluido del detector |
| Remaches de una misma pieza | marca 2 de 3 | Las cajas son precisas, pero no siempre marca todos los remaches → el operario revisa el mango completo |

**Se probó y descartó** que el problema fuera la resolución: con mosaicos a resolución nativa
(ronda 4) los orificios se veían a su tamaño real y el modelo siguió sin reconocerlos.
**Conclusión: el límite es la variedad de apariencias del defecto (cada una vista en 1–2 machetes),
no la cantidad de fotos ni el método.**

## Implicaciones para el plan
- **Datos por defecto:** con 3 machetes distintos el remache metálico generalizó (AUC 0.99); con 1–2
  machetes no. Para la tabla de datos de producción: pedir **muchos machetes distintos por cada tipo
  y apariencia de defecto**, no muchas fotos del mismo machete.
- **Modo c:** las etiquetas por tipo ya están en el dataset. Pasar a modo c es reentrenar con
  `single_cls=False` cuando haya datos suficientes de cada tipo.
- **Desvío de mango:** proponer un método geométrico (segmentar mango y hoja, medir el ángulo).
- **Captura:** distancia fija, vistas fijas por machete y fotos originales sin compresión.
- **Humano en el bucle:** el modelo no da falsas alarmas, pero puede omitir subtipos no aprendidos →
  el operario confirma las piezas marcadas y se muestrean las aprobadas.
