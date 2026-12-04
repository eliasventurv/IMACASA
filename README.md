# IMACASA Vision — Inspección visual asistida por IA, estación PC10 (montaje)

Entrega final del reto IMACASA (Ingeniería de la IA). Es un servicio de inferencia en Docker que recibe
la foto de un machete y responde **OK / DEFECTO** junto con las cajas de los remaches mal prensados
(**modo b**). Incluye además el plan para llevarlo a planta.

## 🌐 Servicio en vivo (túnel)

**URL pública fija (ngrok):** https://boil-confiding-default.ngrok-free.dev

```bash
curl -i https://boil-confiding-default.ngrok-free.dev/health                     # 200 {"status":"ok"}
curl -i https://boil-confiding-default.ngrok-free.dev/info                       # 401 sin credenciales
curl -i -u <usuario>:<contraseña> https://boil-confiding-default.ngrok-free.dev/info   # 200 + JSON
curl -i -u <usuario>:<contraseña> -F "file=@ParteDocker/samples/defecto_remache_mal_prensado.jpg" \
     https://boil-confiding-default.ngrok-free.dev/predict                        # 200 + DEFECTO
```

Interfaz para IMACASA: abrir la misma URL en el navegador. Las credenciales están en la portada del
informe (no se publican en el repositorio).

| Qué | Dónde |
|---|---|
| **Servicio (API + interfaz + Docker)**: lo que se prueba en vivo | [`ParteDocker/`](ParteDocker/README.md) |
| Integración continua | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| Modelo v1 (champion), resultados y fotos de prueba | [`Modelo/IMACASA_modelo_v1/`](Modelo/IMACASA_modelo_v1/LEEME.md) |
| Modelo v1.1 (challenger rechazado) | `Modelo/IMACASA_modelo_v1.1/` |
| Código de entrenamiento y validación cruzada | [`Modelo/entrenamiento/`](Modelo/entrenamiento/README.md) |
| Versionado de datos (manifiesto con hashes) | `Modelo/datos/` y `Modelo/mlops/manifiesto_datos.py` |
| MLOps: versionado, CI/CD, monitoreo, reentrenamiento | [`ParteDocker/docs/MLOPS.md`](ParteDocker/docs/MLOPS.md) |
| Estimación de datos para producción | [`ParteDocker/docs/ESTIMACION_DATOS.md`](ParteDocker/docs/ESTIMACION_DATOS.md) |
| Bosquejo de la estación en planta | [`ParteDocker/docs/bosquejo_estacion_PC10.svg`](ParteDocker/docs/bosquejo_estacion_PC10.svg) |
| Guion de la demo | [`ParteDocker/docs/DEMO.md`](ParteDocker/docs/DEMO.md) |
| Dashboard local anterior (versión previa de la interfaz) | `FrontEnd/` |

## Arranque rápido

```bash
cd ParteDocker
cp .env.example .env          # poner usuario y contraseña propios
docker compose up --build -d
curl http://localhost:8000/health        # {"status":"ok"}
```

Para la presentación se expone con una URL fija: `.\scripts\tunnel.ps1 -NgrokUrl https://boil-confiding-default.ngrok-free.dev`.
Las credenciales se entregan en la portada del informe, no en este repositorio.

## Qué hace el modelo (y qué no)

| | |
|---|---|
| ✅ Detecta y localiza | Remaches metálicos mal prensados en mangos de madera: 6 de 7 en validación cruzada por machete, AUC 0.99, 0 falsas alarmas en 104 fotos OK |
| ❌ No detecta (documentado) | Abertura de mango plástico, orificios vacíos y desvío de mango |
| Test fijo (22 fotos, usado una vez) | TP 1 · FN 2 · FP 0 · TN 19: cuando dice DEFECTO acierta; un OK no garantiza la pieza → humano en el bucle |

## Integración de las 3 estaciones (PC08, PC10 y PC12)

Cada estación tiene su propio detector, porque los defectos son distintos: enderezado, montaje e
inyectado. Todas comparten **el mismo contrato de API, el mismo esquema de versionado y el mismo
log**. Un nodo edge por estación evita depender de la red para inspeccionar, y un servidor de planta
concentra los registros, los datos para reentrenar y el registro de modelos.

```mermaid
flowchart LR
  subgraph PC08[PC08 · Enderezado]
    C8[Cámara] --> E8[Edge: Docker /predict<br/>modelo PC08]
    E8 --> M8[Monitor QA]
  end
  subgraph PC10[PC10 · Montaje]
    C10[Cámara] --> E10[Edge: Docker /predict<br/>modelo PC10 v1]
    E10 --> M10[Monitor QA]
  end
  subgraph PC12[PC12 · Inyectado]
    C12[Cámara] --> E12[Edge: Docker /predict<br/>modelo PC12]
    E12 --> M12[Monitor QA]
  end
  E8 & E10 & E12 -->|log JSONL: estación, pieza,<br/>versión de modelo y datos| S[(Servidor de planta<br/>registros + fotos + registry)]
  S --> D[Tablero de Calidad<br/>tasa de defecto por estación y lote]
  S -->|fotos corregidas por QA| R[Reentrenamiento<br/>por estación]
  R -->|champion/challenger<br/>en test fijo| S
  S -->|despliegue de la versión aprobada| E8 & E10 & E12
```

- **Trazabilidad entre estaciones:** el código del machete en la cuna liga los veredictos de PC08,
  PC10 y PC12 de la misma pieza. Así un defecto encontrado tarde se puede rastrear hasta la estación
  que debió detectarlo.
- **Despliegue independiente:** cada estación actualiza su modelo sin tocar las otras, porque el
  contrato no cambia.

## Equipo

| Integrante | Parte |
|---|---|
| Lilly Flores | Dataset y entrenamiento del modelo (`Modelo/`) |
| Elias Ventura | Servicio en Docker, API, CI e interfaz (`ParteDocker/`) |
| Andrés Aviles | Informe, plan de implementación y presupuesto |

## Licencia

El modelo usa Ultralytics YOLO (AGPL-3.0). Para un uso productivo propietario se debe evaluar la
licencia Enterprise de Ultralytics.
