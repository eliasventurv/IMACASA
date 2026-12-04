# Guía del reporte – Entrega 2, Reto IMACASA

Formato: **PDF de máximo 25 páginas sin anexos**, referencias en **APA o IEEE** (una sola, consistente).
**Portada:** equipo, estación (PC08/PC10/PC12), **enlace al repositorio**, **URL del túnel** y **credenciales**.
El profesor prueba `/health`, `/info` y `/predict` en vivo y de forma automatizada: necesita la URL **antes** de la presentación.

Abajo, cada sección en el orden del PDF: qué debe llevar, quién la escribe, qué material ya tenemos y qué falta.
Las cifras salen de `resultados/RESULTADOS.md`.

---

## 1. Resumen ejecutivo (½ página) — Persona 3
- Problema: inspección visual de defectos en mangos de machete.
- Qué se entrega: servicio en Docker que recibe una foto y devuelve OK/DEFECTO + ubicación del defecto (modo b).
- Resultado en una frase: *"Detecta remaches mal prensados en mangos de madera (86 % en machetes no vistos) sin
  falsas alarmas (0 de 104 fotos OK); los demás tipos de defecto no tienen datos suficientes y el plan explica cómo conseguirlos."*

## 2. Alcance del detector (sección II del PDF) — Persona 3 con datos de Lilly · *15 pts junto con la sección 4*
Declarar **modo (b): detección y localización**, y justificarlo:
- (a) se queda corto: el modelo ya localiza el defecto (cajas con IoU 0.60–0.78 contra la etiqueta real).
- (c) no se puede sustentar: el desvío de mango se detectó **0 de 9** veces y la abertura plástica **0 de 4**;
  un modo c respondería siempre "mal_prensado". Cita útil del PDF: *"Elegir (a) con un análisis honesto vale más
  que prometer (c) y no sustentarlo."*
- El modo c queda **preparado**: el dataset conserva las etiquetas por tipo; pasar a c es reentrenar con
  `single_cls=False` cuando haya datos por tipo (ver sección 8).

## 3. Servicio de inferencia en Docker (sección III) — Persona 2 · *20 pts*
- Los 3 endpoints, la autenticación y el contrato exacto de `/predict` (copiar el JSON del PDF).
- Dockerfile, cómo se levanta y el túnel con URL fija.
- Capturas de los 4 `curl` de la prueba en vivo (200, 401, 200 + JSON, 200 + veredicto).
- Rendimiento: ~0.4 s por foto en CPU (`inference_ms`).
- **Falta:** todo esto lo produce Persona 2.

## 4. Demo del modelo de visión (sección IV) — Lilly · *15 pts*
**4.1 Datos.** 143 fotos tomadas en planta (Galaxy A24, sin iluminación controlada), 141 etiquetadas en Roboflow
(polígonos). Por qué se descartaron las fotos de WhatsApp (compresión) y los datasets de internet (otro dominio).
Criterios de etiquetado y por qué se eliminó la clase "oxidación" (no confirmable visualmente, 1 instancia).

**4.2 Pipeline** (lo pide el PDF explícitamente: *preproceso → modelo → postproceso → respuesta*). Diagrama:
1. **Preproceso:** lectura de bytes → corrección de rotación EXIF → RGB → redimensión a 1600 px (lado mayor).
2. **Modelo:** YOLO11s-seg (Ultralytics 8.4), una clase "defecto".
3. **Postproceso:** filtro por umbral 0.45 → cajas convertidas a `[x, y, w, h]` en píxeles de la foto original →
   veredicto = DEFECTO si hay alguna caja; `confidence` = score máximo (o 1 − score máximo si es OK).
4. **Respuesta:** JSON del contrato.

**4.3 Entrenamiento y validación.** Split **por machete** (no por foto) para evitar fuga de datos. Aumentaciones
(copy-paste entre fotos, mixup, mosaic, rotación, escala, volteos, brillo), sobremuestreo ×3 de fotos con defecto.
Tabla de las **4 rondas de validación cruzada** (en RESULTADOS.md): de AUC 0.52 (azar) a 0.82, y qué aprendimos en
cada una. Es la mejor evidencia de un trabajo de ingeniería serio: se probó, se midió y se corrigió.

**4.4 Ejemplos reales corriendo el servicio** (el PDF los pide con la respuesta JSON y la imagen con cajas):
| Caso | Foto (`samples/`) | Qué mostrar |
|---|---|---|
| OK | `ok_machete_sin_defecto.jpg` | JSON con `verdict: OK` |
| Con defecto | `defecto_remache_mal_prensado.jpg` | JSON + imagen con las 2 cajas sobre los remaches |
| **Falla** | `falla_abertura_mango_plastico.jpg` | JSON con `verdict: OK` (falso negativo) + explicación |

Las imágenes con cajas deben salir **del servicio corriendo** (Persona 2). Como respaldo, están las de
`resultados/test_fotos_anotadas/` (verde = real, rojo = predicción).

**4.5 Métricas y fallas, explicadas con honestidad** (el PDF dice que esa honestidad es parte de la nota):
- Tabla de desempeño por subtipo y resultado en test (TP 1, FN 2, FP 0, TN 19; precisión 1.00).
- Tabla de casos de falla con su causa: abertura plástica (4 ejemplos), orificio vacío (dudoso: ¿diseño o remache
  faltante?), desvío (defecto geométrico), remaches no marcados en una misma pieza.
- Conclusión: el límite es la **variedad de apariencias** del defecto (1–2 machetes por apariencia), no la
  resolución: se probó con mosaicos (ronda 4) y no lo resolvió.

## 5. Esquema de implementación en planta (sección V) — Persona 3 · *10 pts*
Bosquejo **propio** (no copiar la Figura 1 del PDF). Debe decir: quién opera, dónde, con qué dispositivo, cómo se
captura la imagen, cómo se muestra el veredicto y cómo se conecta con el servicio.
Lo que nuestros resultados recomiendan para la estación:
- **Distancia y encuadre fijos** (cuna o tope): los remaches deben verse de ≥ ~90 px.
- **Varias vistas por machete** (cara A, cara B, canto del mango); el machete es DEFECTO si cualquier vista lo es.
- **Luz difusa** controlada; foto original sin compresión.
- Pantalla con OK/DEFECTO + cajas + aviso "revise el mango completo" + botón de QA para confirmar o corregir
  (alimenta el reentrenamiento).

## 6. Prácticas de MLOps (sección VI) — Persona 2 (CI/CD) + Lilly (versionado y reentrenamiento) · *20 pts*
**6.1 CI/CD** (Persona 2): workflow de GitHub Actions con linter + pruebas de contrato + build de Docker en cada push.
Las pruebas pueden usar `samples/` y `samples/resultados_esperados.json`. Explicar el despliegue sin caída del
servicio (p. ej. levantar el contenedor nuevo, verificar `/health` y cambiar el tráfico).

**6.2 Versionado** (Lilly): **DVC** para datos (export de Roboflow v3, splits) y **registro de MLflow** para
modelos (v1 champion, v1.1 challenger). Trazabilidad: cada predicción registra `model_version` y `data_version`
→ *"dado un veredicto, decir con qué datos y qué modelo se produjo"*. **Falta:** implementarlo.

**6.3 Política de reentrenamiento** (obligatoria):
| Punto | Propuesta |
|---|---|
| Disparador | Llegada de N piezas nuevas confirmadas por QA (p. ej. 50 con defecto) **o** drift: sube la tasa de revisiones manuales o cambia la distribución de scores |
| Datos | QA confirma o corrige cada veredicto en la interfaz (humano en el bucle); las piezas nuevas entran agrupadas **por machete** al split, nunca la misma pieza en train y test |
| Compuerta | Champion/challenger sobre un **conjunto de test fijo**: el nuevo modelo reemplaza al actual solo si no aumenta falsas alarmas y mejora la detección. **Ejemplo real:** v1.1 vs v1 → empate → se mantiene v1 (ver RESULTADOS.md) |
| Rollback | El modelo anterior queda en el registro (MLflow); volver es cambiar `best.pt` + `model_config.json` |
| Monitoreo | Por pieza: score, veredicto y versiones. Agregado: tasa de defecto, % de piezas en **zona gris (score 0.20–0.45) → revisión manual**, distribución de scores en el tiempo |

## 7. Plan de desarrollo a 6 meses (sección VII) — Persona 3 · *15 pts*
Fases mes a mes con entregables. Base sugerida:
| Mes | Fase | Entregable |
|---|---|---|
| 1 | Captura | Estación con distancia, luz y vistas fijas; protocolo de captura; criterio de IMACASA sobre orificios |
| 2 | Datos | Fotos de **muchos machetes distintos** por tipo de defecto (tabla de la sección 8), etiquetado |
| 3 | Modelo v2 | Reentrenar; modo c si hay datos por tipo; método geométrico para el desvío de mango |
| 4 | Piloto | Estación en una línea, QA confirma cada veredicto, monitoreo activo |
| 5 | Ajuste | Reentrenamiento con datos del piloto, compuerta champion/challenger |
| 6 | Producción | Despliegue en las 3 estaciones, documentación y traspaso |
También: hardware con rangos de precio (cámara, iluminación, cómputo edge), qué se necesita de IMACASA (acceso a
línea, piezas con y sin defecto, **validación de tolerancias**: ¿cuánto desvío es defecto?), riesgos y
mitigaciones, y el paso demo → piloto → producción.
Siguientes pasos del modelo: más variedad de datos; modo c; **desvío por geometría** (segmentar mango y hoja y medir
el ángulo); detección de anomalías (PatchCore/EfficientAD) entrenada solo con piezas buenas cuando haya vistas fijas.

## 8. Datos para producción (sección VIII) — Persona 3 con datos de Lilly · *10 pts*
Tabla **por defecto** (no una cifra global), con split y **conversión a machetes físicos**. El argumento central
sale de nuestros resultados: **con 3 machetes distintos el remache generalizó (AUC 0.99); con 1–2 no.**
Lo que limita es el número de **machetes distintos**, no el de fotos.
Referencias de orden de magnitud: MVTec AD (cientos de imágenes OK por categoría); detección supervisada (miles de
instancias por clase). Ajustar por tamaño del defecto, variabilidad y desbalance. Dividir por machete físico.
Filas mínimas: remache mal prensado, abertura de mango plástico, orificio sin remache (si IMACASA confirma que es
defecto), desvío de mango (enfoque geométrico: necesita menos ejemplos, pero tolerancias de IMACASA).

## 9. Arquitectura e integración de las 3 estaciones (PC08/PC10/PC12) — Persona 3 · *5 pts*
Diagrama: cada estación captura y envía la foto → servicio de inferencia (un modelo por estación o uno común) →
registro central (veredictos, versiones, confirmaciones de QA) → reentrenamiento y registro de modelos → despliegue
a las estaciones. Si es edge o nube, y por qué.

## 10. Conclusiones y limitaciones (½ página) — Persona 3
Qué funciona, qué no y por qué, qué se necesita para pasar a producción.

## Referencias sugeridas (verificar los datos completos antes de citarlas)
- Jocher, G., Qiu, J. & Chaurasia, A. (2024). *Ultralytics YOLO11*. GitHub.
- Bergmann, P. et al. (2019). MVTec AD – A comprehensive real-world dataset for unsupervised anomaly detection. *CVPR*.
- Bergmann, P. et al. (2022). Beyond dents and scratches: Logical constraints in unsupervised anomaly detection and localization (MVTec LOCO AD). *IJCV*.
- Ghiasi, G. et al. (2021). Simple copy-paste is a strong data augmentation method for instance segmentation. *CVPR*.
- Bochkovskiy, A., Wang, C.-Y. & Liao, H.-Y. M. (2020). YOLOv4 (aumentación mosaic). *arXiv:2004.10934*.
- Roth, K. et al. (2022). Towards total recall in industrial anomaly detection (PatchCore). *CVPR*.
- Zaharia, M. et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Eng. Bull.*
- Iterative. *DVC: Data Version Control* (documentación).

## Checklist final
- [ ] Portada con repo, URL del túnel y credenciales (y la URL enviada al profesor **antes**)
- [ ] Modo b declarado y justificado
- [ ] Pipeline preproceso → modelo → postproceso → respuesta
- [ ] Ejemplo OK + ejemplo con defecto (JSON + imagen con cajas) + **un caso de falla explicado**
- [ ] Bosquejo propio de la estación
- [ ] CI/CD (workflow) + versionado (DVC + MLflow) + política de reentrenamiento con compuerta, rollback y monitoreo
- [ ] Plan mes a mes, hardware con rangos, necesidades, riesgos
- [ ] Tabla de datos por defecto, con split y conversión a machetes físicos
- [ ] Integración PC08/PC10/PC12
- [ ] ≤ 25 páginas sin anexos, referencias en un solo formato
- [ ] Interfaz mínima para mostrar a IMACASA
