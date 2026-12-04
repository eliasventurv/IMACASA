# Imágenes de prueba (`samples/`)

Tres fotos originales de la planta IMACASA (Galaxy A24, 2026-11-11) para probar `/predict`
y mostrar el demo. Ninguna se usó para entrenar el modelo v1.1: las tres son de **test**.

| Archivo | Foto original | Qué muestra | Resultado del modelo v1 |
|---|---|---|---|
| `defecto_remache_mal_prensado.jpg` | `20261111_104630` | Mango de madera con 3 remaches mal prensados | ✅ **DEFECTO** (confidence 0.87), 2 cajas sobre 2 de los 3 remaches |
| `ok_machete_sin_defecto.jpg` | `20261111_105625` | Machete sin defectos | ✅ **OK** (confidence 1.00), 0 cajas |
| `falla_abertura_mango_plastico.jpg` | `20261111_103749` | Abertura entre las mitades de un mango plástico negro (mal prensado) | ❌ **OK**: el modelo **no** lo detecta (falso negativo) |

`resultados_esperados.json` tiene la respuesta completa de `Detector.predecir()` para cada foto
(sin `inference_ms`, que varía). Sirve como prueba de contrato y de regresión.

## Por qué falla la tercera
La abertura de mango plástico tiene solo **4 ejemplos** en todo el dataset (2 machetes). El modelo
aprendió el remache metálico mal prensado de mangos de madera, que se ve muy distinto. Es un
límite de **variedad de datos**, no del método: hacen falta fotos de más machetes con este defecto.

## Alcance del modelo v1.1 (modo b)
- Detecta **remaches mal prensados en mangos de madera**. En validación cruzada por machete:
  86 % detectados (6/7), **0 falsas alarmas en 104 fotos OK**, AUC 0.99.
- Las cajas marcan la ubicación real del remache, pero no siempre marcan **todos** los de una
  misma pieza (aquí: 2 de 3). Con DEFECTO, el operario revisa el mango completo.
- Fuera de alcance: abertura de mango plástico (falla documentada), orificios vacíos (dudosos: no
  se distingue en una foto un orificio de diseño de un remache faltante) y desvío de mango.

## Probar contra la API
```bash
curl -i -u <cred> -F "file=@samples/defecto_remache_mal_prensado.jpg"  https://<url>/predict   # DEFECTO
curl -i -u <cred> -F "file=@samples/ok_machete_sin_defecto.jpg"        https://<url>/predict   # OK
curl -i -u <cred> -F "file=@samples/falla_abertura_mango_plastico.jpg" https://<url>/predict   # OK (falla conocida)
```
