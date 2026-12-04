# Estimación de datos para producción — PC10 (montaje)

Responde a la sección VIII de la Entrega 2: cuántas imágenes hacen falta para una versión de
producción, **argumentado por defecto**, dividido **por machete físico** y convertido a número de
machetes a capturar.

## 1. Lo que enseñó el demo

El modelo v1 se entrenó con 141 fotos. En validación cruzada por machete, el resultado dependió de
**cuántos machetes distintos** mostraban cada apariencia del defecto, no de cuántas fotos había:

| Apariencia | Machetes distintos en el dataset | Resultado (fotos de machetes no vistos) |
|---|---|---|
| Remache metálico mal prensado (madera) | 3 | 6 de 7 detectadas, AUC 0.99, 0 falsas alarmas |
| Abertura entre mitades de mango plástico | 2 | 0 de 4 |
| Orificio vacío / remache faltante | 1 | 0 de 5 (además, ambiguo sin especificación del SKU) |
| Desvío de mango | 10 fotos | 0 de 9 (es geometría, no textura) |

Ver el detalle en `Modelo/IMACASA_modelo_v1/resultados/RESULTADOS.md`.

La ronda con mosaicos a resolución nativa descartó que el límite fuera la resolución. **La unidad de
datos es el machete, no la foto**: diez fotos del mismo machete aportan casi lo mismo que una.

## 2. Referencias de orden de magnitud

- **Detección de anomalías:** MVTec AD entrena con unas 60–400 imágenes *sin defecto* por categoría
  (Bergmann et al., 2019); PatchCore alcanza buen desempeño en ese régimen (Roth et al., 2022).
- **Detección supervisada:** la guía de Ultralytics recomienda del orden de 1 500 imágenes y 10 000
  instancias por clase para resultados robustos. En una cabina con captura controlada (fondo, luz y
  distancia fijos) la variabilidad es mucho menor que en fotos generales, por eso ajustamos hacia
  abajo y lo validamos con curvas de aprendizaje.

## 3. Tabla de estimación (una fila por defecto de PC10)

Protocolo de captura: cabina fija, **2 vistas por machete** (cacha cara A y cara B; el desvío usa 1
vista cenital). Fotos = machetes × vistas.

| Defecto | Método | OK (fotos) | Con defecto (fotos) | Machetes a capturar | Split por machete | Argumento |
|---|---|---:|---:|---|---|---|
| Remache metálico mal prensado | Detección supervisada (YOLO, modo b→c) | 600 | 400 (~1 000 instancias) | 300 OK + 200 defectuosos (≈40 por SKU × 5 SKU con remache) | 70/15/15 | Ya generalizó con solo 3 machetes; el defecto es pequeño (~1 % de la foto) y cambia con el tono de la madera y el SKU. Lo que hace falta es diversidad de SKU, no volumen. |
| Abertura entre mitades de mango plástico | Detección supervisada + luz rasante | 500 | 500 | 250 OK + 250 defectuosos | 70/15/15 | **Peor caso:** la abertura es fina, de ancho variable, y el plástico refleja. Con 2 machetes no se aprendió nada (0/4). |
| Remache faltante / orificio vacío | Contar remaches contra el patrón esperado por SKU | comparte las fotos OK de arriba | 150 | 75 defectuosos + ficha de diseño por SKU | 70/15/15 | No es un problema de textura: un orificio de diseño y un remache faltante se ven igual. Con la especificación del SKU, basta detectar remaches (abundan en las fotos OK) y comparar el conteo. |
| Desvío / caída de mango | Segmentar hoja y mango, medir el ángulo | 200 | 100 | 200 OK + 100 desviados, **con el ángulo medido** (goniómetro) | 70/15/15 | Es una medida, no una apariencia (0/9 con detector). Se necesitan pocos machetes, pero bien medidos, para calibrar la tolerancia que fije Calidad. |
| Defectos no catalogados (respaldo) | Detección de anomalías (PatchCore) | 400 por SKU y vista | 50 (solo para fijar el umbral) | Reutiliza los machetes OK | — | Detecta lo "distinto a lo normal" sin etiquetar cada tipo; sirve de red de seguridad para defectos raros. |

### Conversión a machetes físicos

| | Machetes |
|---|---:|
| OK de madera (remache, faltante, desvío y anomalías los comparten) | ≈ 300 |
| OK de plástico | ≈ 250 |
| Defectuosos (200 + 250 + 75 + 100) | ≈ 625 |
| **Total** | **≈ 1 175 machetes, ≈ 2 300 fotos** |

A ~1 minuto por machete en la cabina son unas 20 horas de captura. Los defectuosos son el cuello de
botella: **IMACASA debe apartar las piezas rechazadas en PC10** (en vez de retrabajarlas de
inmediato) durante el mes 1–3 del plan, y Calidad debe confirmar la etiqueta de cada una.

## 4. Reglas del split

1. **Por machete físico, nunca por foto.** Todas las vistas de un machete van al mismo split; el ID
   del machete se registra al capturar (etiqueta o código en la cuna).
2. Estratificado por SKU y por tipo de defecto, para que cada split tenga todos los casos.
3. El **test queda congelado** y es el conjunto fijo de la compuerta champion/challenger
   (`model/registry.json`). Se amplía solo al abrir una versión mayor de datos, nunca con fotos
   usadas para elegir el umbral.
4. Cada versión de datos se publica con su manifiesto de hashes (`Modelo/mlops/manifiesto_datos.py`).

## 5. Cómo validar que alcanza

Entrenar con 25 %, 50 %, 75 % y 100 % de los machetes y graficar el recall por foto en el test. Si
la curva sigue subiendo al 100 %, faltan datos de ese defecto; si se aplana, el cuello de botella está
en la captura o en la definición del defecto, no en el volumen.

## Referencias

- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). MVTec AD — A comprehensive real-world
  dataset for unsupervised anomaly detection. *CVPR*.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). Towards total recall
  in industrial anomaly detection. *CVPR*.
- Ultralytics. *Tips for best training results*. https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/
