# Demo — IMACASA Vision v1

## Arranque local

```bash
cp .env.example .env
docker compose up --build -d
curl http://localhost:8000/health
# {"status":"ok"}
```

Abrir <http://localhost:8000> e iniciar sesión con las credenciales de `.env`
(`AUTH_USER` / `AUTH_PASS`).

## Guion de la demo (5 minutos)

1. **Contexto** (30 s): estación PC10 de montaje de machetes; el inspector revisa
   el mango completo; la IA es un apoyo, no reemplaza al operario.
2. **`/health` y `/info`** (30 s): mostrar que `/health` no pide auth y `/info`
   devuelve `mode: b`, `model: v1`, `conf_threshold: 0.45`, `data_version`.
3. **Caso DEFECTO** (1 min): subir `defecto_remache_mal_prensado.jpg`.
   - Veredicto `DEFECTO`, 2 cajas, confianza ≈ 0.83, ~0.4 s en CPU.
   - Leer la advertencia: **"Revise el mango completo"**. La foto tiene 3
     remaches malos y el modelo marca 2: las cajas no son exhaustivas.
4. **Caso OK** (1 min): subir `ok_machete_sin_defecto.jpg`.
   - Veredicto `OK`, 0 cajas, confianza ≈ 0.97.
5. **Falla conocida** (1 min): subir `falla_abertura_mango_plastico.jpg`.
   - El modelo dice `OK`, pero hay una abertura entre las mitades del mango
     plástico. Explicar por qué: solo 4 ejemplos en el dataset, el modelo se
     entrenó para remaches mal prensados en madera.
6. **Límites y siguiente paso** (1 min): modo b, recall 0.33 en test, 0 falsas
   alarmas en 104 piezas OK; plan de reentrenamiento en `docs/MLOPS.md`.

## Comandos de respaldo

```powershell
# Windows
.\scripts\demo.ps1
```

```bash
# Linux/macOS
AUTH="$AUTH_USER:$AUTH_PASS"
curl -u "$AUTH" http://localhost:8000/info
curl -u "$AUTH" -F "file=@samples/defecto_remache_mal_prensado.jpg" \
  http://localhost:8000/predict
```

## Túnel público

```powershell
.\scripts\tunnel.ps1
```

Para la presentación se usa una **URL fija** (el profesor la prueba de forma
automatizada y necesita conocerla antes): `.\scripts	unnel.ps1 -NgrokUrl
https://<dominio>.ngrok-free.app`. Sin parámetros el script usa Cloudflare Quick
Tunnel, cuya URL cambia en cada arranque: solo sirve para pruebas.

> El túnel expone la demo a Internet. Usar credenciales de demo y apagarlo al
> terminar.

## Qué mostrar en pantalla

| Elemento | Mensaje |
|---|---|
| Veredicto | `OK` verde / `DEFECTO` rojo |
| Confianza | porcentaje con un decimal |
| Detecciones | número de cajas |
| Tiempo | ms de inferencia |
| Advertencia | "Revise el mango completo" solo en DEFECTO |
| Panel de límites | qué detecta y qué no |

## Resultados esperados (contrato)

| Sample | Veredicto | Detecciones | Confianza |
|---|---|---:|---:|
| `defecto_remache_mal_prensado.jpg` | DEFECTO | 2 | 0.8262 |
| `ok_machete_sin_defecto.jpg` | OK | 0 | 0.9705 |
| `falla_abertura_mango_plastico.jpg` | OK | 0 | 1.0000 |
