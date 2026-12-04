# Contexto del trabajo del modelo (2–3 dic 2026) — para escribir el reporte

Resumen de todo lo que se hizo en la parte de dataset y modelo, en orden, con las cifras y el porqué de cada
decisión. Qué va en cada sección del reporte: `IMACASA_modelo_v1/GUIA_REPORTE.md`.
Cifras y tablas listas para copiar: `IMACASA_modelo_v1/resultados/RESULTADOS.md`.

---

## 1. Punto de partida
- 143 fotos originales tomadas en planta IMACASA (Galaxy A24, 11-nov-2026, fondo de papel kraft, sin luz controlada).
  141 etiquetadas en Roboflow con polígonos: 113 sin defecto y 28 con defecto.
  - `mal_prensado`: 38 instancias en 18 fotos.
  - `desvio_de_mango`: 11 instancias en 10 fotos.
  - `oxidacion` se eliminó antes (no se podía confirmar visualmente y había 1 sola instancia).
- Alcance elegido: **modo (b)**, detección y localización sin decir el tipo de defecto.
- **Split por machete, no por foto** (fotos agrupadas por hora de captura) para que el mismo machete nunca quede
  en train y en test: train 97 fotos (20 con defecto), val 22 (4) y test 22 (4).

## 2. Primer entrenamiento: sobreajuste
- YOLO11s-seg, una sola clase, 1280 px, aumentaciones de Ultralytics. Dos corridas: base (exp1) y con
  aumentación reforzada (exp2: fotos con defecto ×3, copy-paste 0.5, mixup 0.1).
- Resultado: **mAP50 en train 0.92 y en val 0.00**. El modelo memorizaba los 20 casos de entrenamiento y no
  generalizaba.
- Además, val tenía solo 4 defectos: cada acierto o fallo movía el recall 25 puntos. Con eso no se podía medir nada.

## 3. Validación cruzada por machete (para medir bien)
Como 4 defectos en val no alcanzan para medir, se pasó a validación cruzada **por grupos de machete**: cada foto
la evalúa un modelo que nunca vio ese machete. Test (22 fotos) quedó aparte y se usó una sola vez al final.
Métrica principal: **AUC por foto** (0.5 = azar, 1.0 = perfecto), que es lo que importa para el veredicto OK/DEFECTO.

| Ronda | Qué se cambió | AUC por foto | Qué se aprendió |
|---|---|---|---|
| 1 | 2 clases, 5 folds | **0.52** (azar) | El **desvío de mango no se detectó nunca (0 de 9)**: es un defecto de geometría (ángulo mango/hoja), no de textura. Además, Ultralytics elegía el "mejor" modelo con un val de 4 defectos, y a veces se quedaba con uno casi sin entrenar (época 3) |
| 2 | **Solo `mal_prensado`**, 60 épocas fijas, modelo de la última época, 4 folds (uno por cada machete con defecto) | 0.76 | En los remaches metálicos de tamaño normal: AUC 0.97–1.0. Fallan dos casos |
| 3 | + **1600 px** + copy-paste en modo "mixup" (pega defectos de otra foto, también en fotos OK) | **0.82** | Mejor configuración. Con cualquier umbral entre 0.34 y 0.57: 7/15 detectados y **0 falsas alarmas en 104 fotos OK** |
| 4 | **Mosaicos** de 1280 px a resolución nativa (entrenamiento e inferencia) | 0.79 | +1 detección, pero ~4–5× más lento y **no rescató los casos difíciles** → descartado |

### Qué se descubrió de los casos que fallan
El "mal prensado" del dataset tiene en realidad 3 apariencias distintas, y el modelo solo aprende la que tiene
variedad suficiente:

| Apariencia | Machetes en el dataset | Resultado |
|---|---|---|
| **Remache metálico mal prensado** (mango de madera) | 3 | ✅ 6 de 7 fotos detectadas (86 %), AUC 0.99, 0 falsas alarmas |
| Orificio vacío / oscuro en la madera (sin remache) | 1 | ❌ 0 de 5. **Dudoso**: en una foto no se distingue un orificio de diseño de un remache faltante → requiere criterio de IMACASA |
| Abertura entre las mitades de un mango plástico | 2 | ❌ 0 de 4, solo hay 4 ejemplos |

- La ronda 4 probó si el problema era **resolución**: con mosaicos los orificios se veían a su tamaño real y el
  modelo siguió sin reconocerlos. **Conclusión: el límite es la variedad de apariencias (machetes distintos por
  tipo de defecto), no la cantidad de fotos ni el método.** Este es el argumento central de la sección de datos
  para producción.

## 4. Modelo final v1
- Receta de la ronda 3, entrenado con train+val (119 fotos), 60 épocas, **umbral 0.45** (punto medio del rango sin
  falsas alarmas, elegido en validación cruzada, sin tocar test).
- **Test, usado una sola vez:** TP 1, FN 2, FP 0, TN 19. Precisión 1.00, recall 0.33, mAP50 de cajas 0.595.
  - TP: foto 104630, remaches mal prensados, score 0.85. Las cajas caen sobre los remaches (IoU 0.78 y 0.60),
    pero marca 2 de los 3.
  - FN: fotos 104247 y 103749, **las dos de abertura de mango plástico** (score 0.00). Es exactamente lo que
    predijo la validación cruzada.
- Tiempo: ~0.1 s por foto en GPU y **~0.4 s en CPU** (Docker).

## 5. Challenger v1.1 (ejemplo real de compuerta champion/challenger)
- Cambios: entrenado **sin las 6 fotos dudosas** de orificios + **umbral de cajas 0.20** cuando el veredicto ya es
  DEFECTO (en validación cruzada marcaba 17/19 remaches en vez de 16/19, sin cajas falsas).
- También se probó TTA (test-time augmentation) y se descartó: Ultralytics no lo aplica en modelos de segmentación.
- En el **mismo test fijo**: TP 1 / FN 2 / FP 0 / TN 19, igual que el v1. Score del remache 0.87 (v1: 0.85).
- **Decisión: se mantiene el v1.** El challenger no supera al champion de forma medible. Sirve como ejemplo de la
  política de reentrenamiento: un modelo nuevo solo reemplaza al de producción si mejora en el conjunto fijo; el
  anterior queda guardado para rollback.

## 6. Decisiones de alcance (para defender en la presentación)
- **Modo b, no c:** en modo c el modelo respondería siempre "mal_prensado". No hay evidencia de que distinga tipos
  (desvío 0/9, abertura 0/4). El PDF lo dice: *"Elegir (a) con un análisis honesto vale más que prometer (c) y no
  sustentarlo."* El modo c queda preparado: las etiquetas por tipo están en el dataset y pasar a c es reentrenar
  con `single_cls=False` cuando haya datos.
- **Qué hace bien el demo:** detectar y localizar remaches mal prensados en mangos de madera a distancia normal,
  sin falsas alarmas. **Cuando dice DEFECTO, acierta siempre; cuando dice OK, puede estar pasando por alto un
  subtipo que no aprendió.** Por eso: humano en el bucle y "revise el mango completo".
- **Zona gris para revisión manual:** score entre 0.20 y 0.45. Las fotos OK nunca pasaron de 0.33 y los remaches
  detectados quedaron en 0.58 o más.

## 7. Infraestructura del entrenamiento (para "reproducibilidad" y calidad del repo)
- Windows nativo, Python 3.10, torch 2.6 + CUDA, Ultralytics 8.4.177, RTX 4050 Laptop (6 GB).
- Pipelines en PowerShell (`final/entrenamiento/pipeline_*.ps1`), cada uno reanudable desde `last.pt` si se corta.
- **Protección térmica** (`termico.py`): la laptop se sobrecalentó y se apagó a mitad de una corrida. Se agregó un
  callback que pausa el entrenamiento si la GPU pasa de 83 °C o el sistema de 92 °C, y caché de imágenes en RAM
  para bajar la carga de CPU. Así se recuperó el progreso sin empezar de cero.
- Semilla fija (42), splits guardados en CSV y configuración de cada corrida guardada por Ultralytics (`args.yaml`).

## 8. Dónde está cada cosa
| Qué | Dónde |
|---|---|
| **Paquete para el equipo (subir a Drive)** | `final/IMACASA_modelo_v1.zip` |
| Guía del reporte sección por sección | `IMACASA_modelo_v1/GUIA_REPORTE.md` |
| Cifras, tablas y fallas | `IMACASA_modelo_v1/resultados/RESULTADOS.md` |
| Fotos de ejemplo (OK, defecto, falla) | `final/samples/` |
| Fotos de test con cajas (verde = real, rojo = predicción) | `IMACASA_modelo_v1/resultados/test_fotos_anotadas/` |
| Resúmenes de las 4 rondas | `IMACASA_modelo_v1/resultados/validacion_cruzada/` |
| Modelo v1 / v1.1 | `final/entrenamiento/model/` / `final/entrenamiento/model_v1.1/` |
| Todas las corridas (curvas, `results.csv`) | `final/entrenamiento/runs/segment/runs_imacasa/` |
| Scripts | `final/entrenamiento/*.py` |

## 9. Estado del servicio (Persona 2, 4-dic-2026)
- **Estación: PC10** (montaje de machetes).
- API FastAPI en Docker **funcionando en local** con el modelo v1: `/health`, `/info` (Basic auth), `/predict`
  (contrato modo b, sin `label`), `/stats` y una interfaz mínima en `/` (login, subida de foto, cajas dibujadas,
  aviso "Revise el mango completo").
- El demo dentro de Docker (CPU) reproduce **exactamente** los resultados esperados de `samples/`:
  defecto → DEFECTO 0.8262 (2 cajas), OK → OK 0.9705, falla → OK 1.0.
- CI en GitHub Actions (ruff + pytest + build Docker + smoke test de `/health`), 22/22 tests pasan.
- Log JSONL por predicción en `logs/predictions.jsonl`; `model/registry.json`, `model/MODEL_CARD.md`, `docs/MLOPS.md`.
- Falta: túnel público.

## 10. Pendientes
- [ ] **DVC + MLflow** (versionado de datos y modelo, registro de v1 champion / v1.1 challenger) → falta saber si
  existe el repo de GitHub del equipo.
- [ ] Persona 2: registrar `model_version` y `data_version` en cada predicción, y la zona gris para revisión manual.
- [ ] Capturas del servicio corriendo con los 3 ejemplos de `samples/` (JSON + imagen con cajas).
- [x] Estación: **PC10**.
- [ ] Túnel con URL **fija** (ver riesgo de Quick Tunnel) y mandarla al profesor antes; fecha de presentación.
