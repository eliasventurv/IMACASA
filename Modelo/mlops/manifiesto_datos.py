"""Genera el manifiesto versionado del dataset (alternativa ligera a DVC).

Por cada foto guarda el SHA-256 de la imagen y de su etiqueta, el split y el grupo
(machete). La huella del dataset es el SHA-256 del manifiesto ordenado: si cambia una
sola imagen, etiqueta o asignación de split, la huella cambia.

La huella corta (12 caracteres) es la que se registra como versión de datos en
`model/registry.json`, así que cada veredicto del log se puede rastrear hasta los datos
exactos con los que se entrenó el modelo que lo produjo.

Uso:
    python manifiesto_datos.py --datos <carpeta con train|val|test/images|labels>
                               --split <split_por_machete.csv> --salida <manifest.csv>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datos", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--salida", required=True, type=Path)
    args = ap.parse_args()

    with args.split.open(encoding="utf-8") as f:
        info = {fila["archivo"]: fila for fila in csv.DictReader(f)}

    filas = []
    for split in ("train", "val", "test"):
        for img in sorted((args.datos / split / "images").glob("*")):
            etiqueta = args.datos / split / "labels" / (img.stem + ".txt")
            meta = info.get(img.name, {})
            filas.append(
                {
                    "archivo": img.name,
                    "split": split,
                    "grupo": meta.get("grupo", ""),
                    "tiene_defecto": meta.get("tiene_defecto", ""),
                    "sha256_imagen": sha256(img),
                    "sha256_etiqueta": sha256(etiqueta) if etiqueta.exists() else "",
                }
            )

    filas.sort(key=lambda r: r["archivo"])
    campos = list(filas[0])
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)

    huella = sha256(args.salida)
    resumen = {
        "dataset": "MachetIA 2 v3 (Roboflow)",
        "fotos": len(filas),
        "por_split": {s: sum(r["split"] == s for r in filas) for s in ("train", "val", "test")},
        "sha256_manifiesto": huella,
        "data_version": f"MachetIA2-v3@{huella[:12]}",
    }
    args.salida.with_suffix(".json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
