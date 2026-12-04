# IMACASA Vision | PC10 Montaje

Interfaz local para el modelo original. No se modificaron `inferencia.py`, `model/best.pt`, `model/model_config.json`, `requirements.txt` ni los datos y resultados originales.

## Inicio en Windows

1. Extraer todo el ZIP y abrir la carpeta `IMACASA_modelo_v1`.
2. Si ya tenés el entorno Python que usa el modelo, activalo y ejecutá `python dashboard_server.py` desde esa carpeta. Esto es preferible si trabajás con un entorno virtual o GPU.
3. Si no tenés el entorno, ejecutar `INSTALAR_DEPENDENCIAS.bat` (usa el requirements original; requiere conexión y una versión de Python compatible con sus dependencias). Luego ejecutar `INICIAR_DASHBOARD.bat`.
4. El navegador abre `http://127.0.0.1:8080/`. Si no se abre automáticamente, ingresar esa dirección manualmente. Mantener la terminal abierta. Ctrl+C detiene el servidor. Para otro puerto: `python dashboard_server.py --port 8081`.

## Presentación

- **Inferencia real:** cargar una imagen o elegir una muestra y pulsar Analizar imagen. El servidor inicializa el `Detector` original una sola vez y transmite su respuesta sin modificarla. No cambia umbrales ni resolución. La primera carga puede tardar.
- **Evidencia previa:** muestra exclusivamente los valores de `samples/resultados_esperados.json` para las tres muestras; no ejecuta inferencia ni inventa tiempos. Sirve como respaldo si el entorno de IA no está instalado. El modo está rotulado y el historial separa ambas fuentes.
- Las cajas se dibujan en coordenadas de la imagen original; ampliar la vista permite inspeccionar remaches pequeños. El modo b no devuelve una etiqueta por detección ni máscaras.
- Historial en memoria de la pestaña, con exportación CSV. No es almacenamiento de producción.
- Rendimiento reproduce métricas del test y la validación cruzada del proyecto. No confundir el 86% del subconjunto de remaches metálicos con el recall global del test (33.3%).

## Alcance

Servidor local en loopback, sin autenticación ni exposición pública. No es una instalación industrial lista para producción. La interfaz no controla una cámara ni altera el modelo. Las otras estaciones no tienen un detector en este paquete. `OK` significa ausencia de cajas que superen el umbral; no garantiza que la pieza esté libre de defectos. La abertura de mango plástico es una falla conocida.

La interfaz usa HTML/CSS/JS sin CDN ni librerías externas; el servidor usa la biblioteca estándar de Python, además de Pillow y el detector existente para las predicciones. `/predict` acepta `multipart/form-data` con el campo `file` o bytes de imagen. `/health` indica el estado de inicialización.
